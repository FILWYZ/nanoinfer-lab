#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>


cudaError_t launch_add_rmsnorm(
    const void* inputs,
    const void* residual,
    const void* weight,
    void* summed,
    void* normalized,
    std::int64_t rows,
    std::int64_t hidden_size,
    float eps,
    cudaStream_t stream);
