#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>


cudaError_t launch_swiglu(
    const void* gate,
    const void* up,
    void* outputs,
    std::int64_t rows,
    std::int64_t width,
    std::int64_t gate_row_stride,
    std::int64_t up_row_stride,
    cudaStream_t stream);
