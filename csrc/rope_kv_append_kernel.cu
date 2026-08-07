#include "rope_kv_append_kernel.h"

#include <cuda_fp16.h>

#include <cstdint>
#include <limits>


namespace {

constexpr int kBlockSize = 256;

__global__ void rope_kv_append_fp16_kernel(
    const __half* __restrict__ queries,
    const __half* __restrict__ keys,
    const __half* __restrict__ values,
    const void* __restrict__ cos_cache,
    const void* __restrict__ sin_cache,
    bool trig_cache_is_half,
    const std::int64_t* __restrict__ position_ids,
    const std::int64_t* __restrict__ slot_ids,
    __half* __restrict__ key_cache,
    __half* __restrict__ value_cache,
    __half* __restrict__ rotated_queries,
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
    std::int64_t total_pairs) {
    const std::int64_t index =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total_pairs) {
        return;
    }

    const std::int64_t pair_dim = head_dim / 2;
    const std::int64_t pair = index % pair_dim;
    const std::int64_t vector_index = index / pair_dim;
    const std::int64_t token = vector_index % sequence_length;
    const std::int64_t head = (vector_index / sequence_length) % heads;
    const std::int64_t batch = vector_index / (sequence_length * heads);
    const std::int64_t left = 2 * pair;
    const std::int64_t right = left + 1;
    const std::int64_t position =
        position_ids[batch * position_stride_b + token * position_stride_t];
    const std::int64_t slot = slot_ids[batch];
    const std::int64_t target_position = start + token;
    const std::int64_t output_base =
        ((batch * heads + head) * sequence_length + token) * head_dim;

    if (position < 0 || position >= max_positions || slot < 0 ||
        slot >= cache_slots || target_position >= cache_capacity) {
        rotated_queries[output_base + left] = __float2half_rn(0.0f);
        rotated_queries[output_base + right] = __float2half_rn(0.0f);
        return;
    }

    const std::int64_t query_base = batch * query_stride_b +
                                    head * query_stride_h +
                                    token * query_stride_t;
    const std::int64_t key_base = batch * key_stride_b +
                                  head * key_stride_h +
                                  token * key_stride_t;
    const std::int64_t value_base = batch * value_stride_b +
                                    head * value_stride_h +
                                    token * value_stride_t;
    const std::int64_t cache_base =
        ((slot * heads + head) * cache_capacity + target_position) * head_dim;
    const std::int64_t rope_index = position * pair_dim + pair;
    const float cosine = trig_cache_is_half
                             ? __half2float(
                                   static_cast<const __half*>(cos_cache)[rope_index])
                             : static_cast<const float*>(cos_cache)[rope_index];
    const float sine = trig_cache_is_half
                           ? __half2float(
                                 static_cast<const __half*>(sin_cache)[rope_index])
                           : static_cast<const float*>(sin_cache)[rope_index];

    const float q0 = __half2float(queries[query_base + left]);
    const float q1 = __half2float(queries[query_base + right]);
    const float k0 = __half2float(keys[key_base + left]);
    const float k1 = __half2float(keys[key_base + right]);
    rotated_queries[output_base + left] =
        __float2half_rn(q0 * cosine - q1 * sine);
    rotated_queries[output_base + right] =
        __float2half_rn(q0 * sine + q1 * cosine);
    key_cache[cache_base + left] =
        __float2half_rn(k0 * cosine - k1 * sine);
    key_cache[cache_base + right] =
        __float2half_rn(k0 * sine + k1 * cosine);
    value_cache[cache_base + left] = values[value_base + left];
    value_cache[cache_base + right] = values[value_base + right];
}

}  // namespace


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
    cudaStream_t stream) {
    if (queries == nullptr || keys == nullptr || values == nullptr ||
        cos_cache == nullptr || sin_cache == nullptr ||
        position_ids == nullptr || slot_ids == nullptr ||
        key_cache == nullptr || value_cache == nullptr ||
        rotated_queries == nullptr || batch_size <= 0 || heads <= 0 ||
        sequence_length <= 0 || head_dim <= 0 || head_dim % 2 != 0 ||
        max_positions <= 0 || cache_slots <= 0 || cache_capacity <= 0 ||
        start < 0 || start + sequence_length > cache_capacity) {
        return cudaErrorInvalidValue;
    }
    const std::int64_t total_pairs =
        batch_size * heads * sequence_length * (head_dim / 2);
    const std::int64_t grid_size =
        (total_pairs + kBlockSize - 1) / kBlockSize;
    if (grid_size > std::numeric_limits<unsigned int>::max()) {
        return cudaErrorInvalidConfiguration;
    }
    rope_kv_append_fp16_kernel<<<
        static_cast<unsigned int>(grid_size),
        kBlockSize,
        0,
        stream>>>(
        static_cast<const __half*>(queries),
        static_cast<const __half*>(keys),
        static_cast<const __half*>(values),
        cos_cache,
        sin_cache,
        trig_cache_is_half,
        position_ids,
        slot_ids,
        static_cast<__half*>(key_cache),
        static_cast<__half*>(value_cache),
        static_cast<__half*>(rotated_queries),
        heads,
        sequence_length,
        head_dim,
        max_positions,
        cache_slots,
        cache_capacity,
        start,
        query_stride_b,
        query_stride_h,
        query_stride_t,
        key_stride_b,
        key_stride_h,
        key_stride_t,
        value_stride_b,
        value_stride_h,
        value_stride_t,
        position_stride_b,
        position_stride_t,
        total_pairs);
    return cudaGetLastError();
}
