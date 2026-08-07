#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>


cudaError_t launch_rope_kv_append(
    const void* queries,
    const void* keys,
    const void* values,
    const void* cos_cache,
    const void* sin_cache,
    bool trig_cache_is_half,
    const std::int64_t* position_ids,
    const std::int64_t* slot_ids,
    void* key_cache,
    void* value_cache,
    void* rotated_queries,
    std::int64_t batch_size,
    std::int64_t heads,
    std::int64_t sequence_length,
    std::int64_t head_dim,
    std::int64_t max_positions,
    std::int64_t cache_slots,
    std::int64_t cache_capacity,
    std::int64_t start,
    std::int64_t query_stride_b,
    std::int64_t query_stride_h,
    std::int64_t query_stride_t,
    std::int64_t key_stride_b,
    std::int64_t key_stride_h,
    std::int64_t key_stride_t,
    std::int64_t value_stride_b,
    std::int64_t value_stride_h,
    std::int64_t value_stride_t,
    std::int64_t position_stride_b,
    std::int64_t position_stride_t,
    cudaStream_t stream);
