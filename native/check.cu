// Standalone correctness check against a double-precision CPU projection.
#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#define CUDA_CHECK(expr) do { auto code = (expr); if (code != cudaSuccess) { \
    std::fprintf(stderr, "%s\n", cudaGetErrorString(code)); std::exit(2); } } while (0)

namespace ninfer::models::mistral5::kernels {
constexpr int hidden = 3072;
}
#include "mn5_reduce.cuh"
#include "project.cuh"

int main() {
    using namespace ninfer::models::mistral5::kernels;
    std::mt19937 rng(42);
    std::normal_distribution<float> next;
    std::vector<float> d(hidden), x(3*257*hidden), got(x.size());
    double norm = 0;
    for (float& a : d) { a = next(rng); norm += double(a)*a; }
    for (float& a : d) { a /= std::sqrt(norm); }
    for (std::size_t i = 0; i < x.size(); ++i) { x[i] = next(rng) + 10*d[i%hidden]; }
    float *device, *dir;
    CUDA_CHECK(cudaMalloc(&device, x.size()*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dir, hidden*sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dir, d.data(), hidden*sizeof(float), cudaMemcpyHostToDevice));
    double worst = 0;
    for (int n : {1, 3, 257}) {
        for (float scale : {-1.f, 0.f, 0.35f, 1.f}) {
            const auto bytes = 3*n*hidden*sizeof(float);
            CUDA_CHECK(cudaMemcpy(device, x.data(), bytes, cudaMemcpyHostToDevice));
            mn5_apply(device, dir, scale, n, nullptr);
            CUDA_CHECK(cudaMemcpy(got.data(), device, bytes, cudaMemcpyDeviceToHost));
            for (int j = 0; j < 3*n; ++j) {
                double dot = 0;
                for (int i = 0; i < hidden; ++i) { dot += double(x[j*hidden+i])*d[i]; }
                for (int i = 0; i < hidden; ++i) {
                    const auto k = j*hidden+i;
                    double error = std::abs(got[k] - (x[k] - scale*dot*d[i]));
                    if (!(error <= 2e-6) || (scale == 0 && error != 0)) { return 1; }
                    worst = std::max(worst, error);
                }
            }
        }
    }
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(dir));
    std::printf("12 CUDA cases passed. Max absolute error %.9g\n", worst);
}
