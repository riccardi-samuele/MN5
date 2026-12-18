#pragma once
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <string>
#include <vector>

namespace ninfer::models::mistral5 {
namespace kernels {
void mn5_write(float*, const Connection&, const B*, const B*, int, cudaStream_t, const float*, float);
void mn5_apply(float*, const float*, float, int, cudaStream_t);
}

class Mn5Steering {
    static constexpr int sites = 32;
    static constexpr int stride = 3 * hidden;
    DeviceBuffer directions, snapshots, writers;
    const char* dump = std::getenv("MN5_CAPTURE");
    float scale = 0;
    bool enabled[sites]{};

public:
    Mn5Steering() {
        const auto* path = std::getenv("MN5_VECTOR");
        if (dump && path) { throw std::invalid_argument("MN5 capture requires unmodified activations"); }
        if (dump) { snapshots = DeviceBuffer(sites * stride * sizeof(float)); }
        if (const auto* file = std::getenv("MN5_WRITERS")) {
            if (dump || path) { throw std::invalid_argument("Conflicting MN5 profiles"); }
            std::vector<float> data(28 * 3 * hidden);
            std::ifstream input(file, std::ios::binary);
            const auto bytes = data.size() * sizeof(float);
            if (!input.read(reinterpret_cast<char*>(data.data()), bytes) || input.peek() != EOF) {
                throw std::runtime_error("Wrong MN5 writer basis size");
            }
            for (int j = 0; j < 28; ++j) {
                for (int k = 0; k < 3; ++k) {
                    for (int m = 0; m <= k; ++m) {
                        double dot = 0;
                        for (int i = 0; i < hidden; ++i)
                            dot += double(data[(3*j+k)*hidden+i]) * data[(3*j+m)*hidden+i];
                        if (!std::isfinite(dot) || std::abs(dot - (m == k ? 1. : 0.)) > 1e-4)
                            throw std::runtime_error("Invalid MN5 writer basis");
                    }
                }
            }
            writers = DeviceBuffer(bytes);
            writers.copy_from_host(data.data(), bytes);
            std::fprintf(stderr, "MN5 writer projection active: blocks 8-35, rank 3, strength 1.15\n");
            return;
        }
        if (!path) { return; }
        const auto* strength = std::getenv("MN5_SCALE");
        scale = strength ? std::stof(strength) : 0;
        if (!std::isfinite(scale) || std::abs(scale) > 1) {
            throw std::invalid_argument("Invalid MN5 scale");
        }
        if (!scale) { return; }
        std::vector<float> data(sites * hidden);
        std::ifstream input(path, std::ios::binary);
        const auto bytes = data.size() * sizeof(float);
        if (!input.read(reinterpret_cast<char*>(data.data()), bytes) || input.peek() != EOF) {
            throw std::runtime_error("Wrong MN5 direction file size");
        }
        for (int j = 0; j < sites; ++j) {
            double norm = 0;
            for (int i = 0; i < hidden; ++i) {
                const double x = data[j * hidden + i];
                norm += x * x;
            }
            if (!norm) { continue; }
            if (!std::isfinite(norm) || std::abs(norm - 1) > 0.0001) {
                throw std::runtime_error("Expected a unit MN5 direction");
            }
            enabled[j] = true;
        }
        directions = DeviceBuffer(bytes);
        directions.copy_from_host(data.data(), bytes);
    }

    void write(int block, float* r, const Connection& c, const kernels::B* y,
               const kernels::B* extra, int n, cudaStream_t stream) {
        if (writers.p && block >= 8 && block <= 35) {
            kernels::mn5_write(r, c, y, extra, n, stream,
                static_cast<const float*>(writers.p) + (block-8)*3*hidden, 1.15f);
        } else {
            kernels::write(r, c, y, extra, n, stream);
        }
    }

    void after(int site, float* residual, int n, cudaStream_t stream) {
        if (directions.p && enabled[site]) {
            kernels::mn5_apply(residual, static_cast<const float*>(directions.p) + site * hidden,
                               scale, n, stream);
        }
        if (dump) {
            CUDA_CHECK(cudaMemcpyAsync(static_cast<float*>(snapshots.p) + site * stride,
                                       residual + (n - 1) * stride, stride * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream));
        }
    }

    void save(cudaStream_t stream) {
        if (!dump) { return; }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> data(sites * stride);
        snapshots.copy_to_host(data.data(), snapshots.bytes);
        const auto temp = std::string(dump) + ".part";
        std::ofstream out(temp, std::ios::binary);
        out.write(reinterpret_cast<const char*>(data.data()), snapshots.bytes);
        out.close();
        if (!out) { throw std::runtime_error("MN5 activation write failed"); }
        std::filesystem::rename(temp, dump);
    }
};
} // namespace ninfer::models::mistral5
