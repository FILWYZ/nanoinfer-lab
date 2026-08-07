#include "swiglu_kernel.h"

#include <cuda_fp16.h>

#include <cstdint>
#include <limits>


namespace {

constexpr int kBlockSize = 256;


__global__ void swiglu_fp16_kernel(
    const __half* __restrict__ gate,
    const __half* __restrict__ up,
    __half* __restrict__ outputs,
    std::int64_t width,
    std::int64_t gate_row_stride,
    std::int64_t up_row_stride,
    std::int64_t total_elements) {
    const std::int64_t index =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total_elements) {
        return;
    }
    const std::int64_t row = index / width;
    const std::int64_t column = index % width;
    const float gate_value =
        __half2float(gate[row * gate_row_stride + column]);
    const float up_value = __half2float(up[row * up_row_stride + column]);
    const float silu_value = gate_value / (1.0f + expf(-gate_value));
    // Match the reference's separate FP16 SiLU output before the multiply.
    const __half rounded_silu = __float2half_rn(silu_value);
    outputs[index] =
        __float2half_rn(__half2float(rounded_silu) * up_value);
}

}  // namespace


cudaError_t launch_swiglu(
    const void* gate,
    const void* up,
    void* outputs,
    std::int64_t rows,
    std::int64_t width,
    std::int64_t gate_row_stride,
    std::int64_t up_row_stride,
    cudaStream_t stream) {
    if (gate == nullptr || up == nullptr || outputs == nullptr || rows <= 0 ||
        width <= 0 || gate_row_stride < width || up_row_stride < width) {
        return cudaErrorInvalidValue;
    }
    const std::int64_t total_elements = rows * width;
    const std::int64_t grid_size =
        (total_elements + kBlockSize - 1) / kBlockSize;
    if (grid_size > std::numeric_limits<unsigned int>::max()) {
        return cudaErrorInvalidConfiguration;
    }
    swiglu_fp16_kernel<<<
        static_cast<unsigned int>(grid_size),
        kBlockSize,
        0,
        stream>>>(
        static_cast<const __half*>(gate),
        static_cast<const __half*>(up),
        static_cast<__half*>(outputs),
        width,
        gate_row_stride,
        up_row_stride,
        total_elements);
    return cudaGetLastError();
}
