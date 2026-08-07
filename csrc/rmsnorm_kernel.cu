#include "rmsnorm_kernel.h"

#include <cuda_fp16.h>

#include <cstdint>
#include <limits>


namespace {

constexpr int kBlockSize = 256;
constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = kBlockSize / kWarpSize;


__device__ __forceinline__ float warp_reduce_sum(float value) {
    for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}


__global__ void rmsnorm_fp16_kernel(
    const __half* __restrict__ inputs,
    const __half* __restrict__ weight,
    __half* __restrict__ outputs,
    std::int64_t hidden_size,
    float eps) {
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    const std::int64_t row_offset = row * hidden_size;
    float local_sum = 0.0f;
    for (std::int64_t column = threadIdx.x; column < hidden_size;
         column += blockDim.x) {
        const float value = __half2float(inputs[row_offset + column]);
        local_sum = fmaf(value, value, local_sum);
    }

    local_sum = warp_reduce_sum(local_sum);
    __shared__ float warp_sums[kWarpsPerBlock];
    __shared__ float inverse_rms;
    const int lane = threadIdx.x % kWarpSize;
    const int warp = threadIdx.x / kWarpSize;
    if (lane == 0) {
        warp_sums[warp] = local_sum;
    }
    __syncthreads();

    if (warp == 0) {
        float block_sum = lane < kWarpsPerBlock ? warp_sums[lane] : 0.0f;
        block_sum = warp_reduce_sum(block_sum);
        if (lane == 0) {
            inverse_rms = rsqrtf(block_sum / static_cast<float>(hidden_size) + eps);
        }
    }
    __syncthreads();

    for (std::int64_t column = threadIdx.x; column < hidden_size;
         column += blockDim.x) {
        const float value = __half2float(inputs[row_offset + column]);
        const float scale = __half2float(weight[column]);
        outputs[row_offset + column] =
            __float2half_rn(value * inverse_rms * scale);
    }
}

}  // namespace


cudaError_t launch_rmsnorm(
    const void* inputs,
    const void* weight,
    void* outputs,
    std::int64_t rows,
    std::int64_t hidden_size,
    float eps,
    cudaStream_t stream) {
    if (inputs == nullptr || weight == nullptr || outputs == nullptr || rows <= 0 ||
        hidden_size <= 0 || !(eps > 0.0f)) {
        return cudaErrorInvalidValue;
    }
    if (rows > std::numeric_limits<unsigned int>::max()) {
        return cudaErrorInvalidConfiguration;
    }
    rmsnorm_fp16_kernel<<<
        static_cast<unsigned int>(rows),
        kBlockSize,
        0,
        stream>>>(
        static_cast<const __half*>(inputs),
        static_cast<const __half*>(weight),
        static_cast<__half*>(outputs),
        hidden_size,
        eps);
    return cudaGetLastError();
}
