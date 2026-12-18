// Project the current writer, before its three branch-specific gains and residual additions.
// The input may combine the shared and routed expert updates by linearity.
namespace ninfer::models::mistral5::kernels {
__device__ void mn5_remove3(float (&x)[12], const float* basis, float strength) {
    float dot[3] = {};
    #pragma unroll
    for (int j = 0; j < 12; ++j) {
        const int i = j * 256 + threadIdx.x;
        #pragma unroll
        for (int k = 0; k < 3; ++k)
            dot[k] = fmaf(x[j], basis[k * 3072 + i], dot[k]);
    }
    #pragma unroll
    for (int k = 0; k < 3; ++k)
        dot[k] = strength * reduce(dot[k]);
    #pragma unroll
    for (int j = 0; j < 12; ++j) {
        const int i = j * 256 + threadIdx.x;
        #pragma unroll
        for (int k = 0; k < 3; ++k)
            x[j] = fmaf(-dot[k], basis[k * 3072 + i], x[j]);
    }
}
} // namespace ninfer::models::mistral5::kernels
