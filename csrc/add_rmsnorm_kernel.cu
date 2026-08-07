#include "add_rmsnorm_kernel.h"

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


__global__ void add_rmsnorm_fp16_kernel(
    const __half* __restrict__ inputs,
    const __half* __restrict__ residual,
    const __half* __restrict__ weight,
    __half* __restrict__ summed,
    __half* __restrict__ normalized,
    std::int64_t hidden_size,
    float eps) {
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    const std::int64_t row_offset = row * hidden_size;
    float local_sum = 0.0f;
    for (std::int64_t column = threadIdx.x; column < hidden_size;
         column += blockDim.x) {
        const std::int64_t index = row_offset + column;
        const float value = __half2float(inputs[index]) +
                            __half2float(residual[index]);
        const __half rounded = __float2half_rn(value);
        summed[index] = rounded;
        const float rounded_value = __half2float(rounded);
        local_sum = fmaf(rounded_value, rounded_value, local_sum);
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
        const std::int64_t index = row_offset + column;
        const float value = __half2float(summed[index]);
        const float scale = __half2float(weight[column]);
        normalized[index] = __float2half_rn(value * inverse_rms * scale);
    }
}

}  // namespace


cudaError_t launch_add_rmsnorm(
    const void* inputs,
    const void* residual,
    const void* weight,
    void* summed,
    void* normalized,
    std::int64_t rows,
    std::int64_t hidden_size,
    float eps,
    cudaStream_t stream) {
    if (inputs == nullptr || residual == nullptr || weight == nullptr ||
        summed == nullptr || normalized == nullptr || rows <= 0 ||
        hidden_size <= 0 || !(eps > 0.0f)) {
        return cudaErrorInvalidValue;
    }
    if (rows > std::numeric_limits<unsigned int>::max()) {
        return cudaErrorInvalidConfiguration;
    }
    add_rmsnorm_fp16_kernel<<<
        static_cast<unsigned int>(rows),
        kBlockSize,
        0,
        stream>>>(
        static_cast<const __half*>(inputs),
        static_cast<const __half*>(residual),
        static_cast<const __half*>(weight),
        static_cast<__half*>(summed),
        static_cast<__half*>(normalized),
        hidden_size,
        eps);
    return cudaGetLastError();
}
