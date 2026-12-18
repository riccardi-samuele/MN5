// One block for each token and residual branch. The layer direction has unit norm.
namespace ninfer::models::mistral5::kernels {
__global__ void mn5_project(float* residual, const float* direction, float scale) {
    auto* row = residual + static_cast<std::size_t>(blockIdx.x) * hidden;
    float dot = 0;
    for (int i = threadIdx.x; i < hidden; i += 256) {
        dot = fmaf(row[i], direction[i], dot);
    }
    const float coefficient = scale * reduce(dot);
    for (int i = threadIdx.x; i < hidden; i += 256) {
        row[i] = fmaf(-coefficient, direction[i], row[i]);
    }
}

void mn5_apply(float* residual, const float* direction, float scale, int n, cudaStream_t stream) {
    mn5_project<<<3 * n, 256, 0, stream>>>(residual, direction, scale);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::models::mistral5::kernels
