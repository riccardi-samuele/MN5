namespace ninfer::models::mistral5::kernels {
__global__ void mn5_write_kernel(float* r, Weight write, Weight retain, const B* update,
                                  const B* extra, const float* basis, float strength) {
    static_assert(hidden == 3072);
    float x[12];
    const auto offset = static_cast<std::size_t>(blockIdx.x) * hidden;
    #pragma unroll
    for (int j = 0; j < 12; ++j) {
        auto i = offset + j * 256 + threadIdx.x;
        x[j] = __bfloat162float(update[i]) + (extra ? __bfloat162float(extra[i]) : 0.f);
    }
    mn5_remove3(x, basis, strength);
    for (int s = 0; s < 3; ++s) {
        const float a = 1.f - 0.1f * sigmoid(-get(retain, s)), b = 2.f * sigmoid(get(write, s));
        float* row = r + 3 * offset + s * hidden;
        #pragma unroll
        for (int j = 0; j < 12; ++j) {
            const int i = j * 256 + threadIdx.x;
            row[i] = a * row[i] + b * x[j];
        }
    }
}

void mn5_write(float* r, const Connection& c, const B* y, const B* extra, int n,
               cudaStream_t stream, const float* basis, float strength) {
    mn5_write_kernel<<<n, 256, 0, stream>>>(r, c.write, c.retention, y, extra, basis, strength);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::models::mistral5::kernels
