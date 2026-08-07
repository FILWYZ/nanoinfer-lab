#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>
#include <torch/library.h>

#include <cstdint>

#include "rope_kv_append_kernel.h"


namespace {

at::Tensor rope_kv_append_cuda(
    const at::Tensor& queries,
    const at::Tensor& keys,
    const at::Tensor& values,
    const at::Tensor& cos_cache,
    const at::Tensor& sin_cache,
    const at::Tensor& position_ids,
    at::Tensor key_cache,
    at::Tensor value_cache,
    const at::Tensor& slot_ids,
    std::int64_t start) {
    const at::Tensor* tensors[] = {
        &queries,
        &keys,
        &values,
        &cos_cache,
        &sin_cache,
        &position_ids,
        &key_cache,
        &value_cache,
        &slot_ids,
    };
    for (const at::Tensor* tensor : tensors) {
        TORCH_CHECK(tensor->is_cuda(), "all tensors must be CUDA tensors");
        TORCH_CHECK(tensor->device() == queries.device(),
                    "all tensors must share one CUDA device");
    }
    TORCH_CHECK(queries.scalar_type() == at::kHalf &&
                    keys.scalar_type() == at::kHalf &&
                    values.scalar_type() == at::kHalf &&
                    key_cache.scalar_type() == at::kHalf &&
                    value_cache.scalar_type() == at::kHalf,
                "Q/K/V and caches must use torch.float16");
    TORCH_CHECK(cos_cache.scalar_type() == sin_cache.scalar_type() &&
                    (cos_cache.scalar_type() == at::kFloat ||
                     cos_cache.scalar_type() == at::kHalf),
                "cos/sin caches must share torch.float16 or torch.float32");
    TORCH_CHECK(position_ids.scalar_type() == at::kLong &&
                    slot_ids.scalar_type() == at::kLong,
                "position_ids and slot_ids must use torch.int64");
    TORCH_CHECK(queries.dim() == 4 && queries.sizes() == keys.sizes() &&
                    queries.sizes() == values.sizes(),
                "Q/K/V must share shape [B,H,T,D]");
    TORCH_CHECK(queries.stride(3) == 1 && keys.stride(3) == 1 &&
                    values.stride(3) == 1,
                "Q/K/V last dimension must be contiguous");
    TORCH_CHECK(key_cache.dim() == 4 &&
                    key_cache.sizes() == value_cache.sizes(),
                "K/V cache must share shape [slots,H,Tmax,D]");
    TORCH_CHECK(key_cache.is_contiguous() && value_cache.is_contiguous(),
                "K/V cache storage must be contiguous");
    TORCH_CHECK(cos_cache.is_contiguous() && sin_cache.is_contiguous(),
                "cos/sin caches must be contiguous");
    TORCH_CHECK(slot_ids.is_contiguous(), "slot_ids must be contiguous");

    const std::int64_t batch_size = queries.size(0);
    const std::int64_t heads = queries.size(1);
    const std::int64_t sequence_length = queries.size(2);
    const std::int64_t head_dim = queries.size(3);
    TORCH_CHECK(head_dim % 2 == 0, "head_dim must be even");
    TORCH_CHECK(position_ids.dim() == 2 &&
                    position_ids.size(0) == batch_size &&
                    position_ids.size(1) == sequence_length,
                "position_ids must have shape [B,T]");
    TORCH_CHECK(slot_ids.dim() == 1 && slot_ids.size(0) == batch_size,
                "slot_ids must have shape [B]");
    TORCH_CHECK(key_cache.size(1) == heads &&
                    key_cache.size(3) == head_dim,
                "cache head layout must match Q/K/V");
    TORCH_CHECK(cos_cache.dim() == 2 &&
                    cos_cache.sizes() == sin_cache.sizes() &&
                    cos_cache.size(1) == head_dim / 2,
                "cos/sin shape must be [max_positions,D/2]");
    TORCH_CHECK(start >= 0 &&
                    start + sequence_length <= key_cache.size(2),
                "append range exceeds cache capacity");

    c10::cuda::CUDAGuard device_guard(queries.device());
    at::Tensor rotated_queries = at::empty(queries.sizes(), queries.options());
    const cudaStream_t stream =
        at::cuda::getCurrentCUDAStream(queries.get_device());
    const bool trig_cache_is_half = cos_cache.scalar_type() == at::kHalf;
    const void* cos_pointer = trig_cache_is_half
                                  ? static_cast<const void*>(
                                        cos_cache.const_data_ptr<at::Half>())
                                  : static_cast<const void*>(
                                        cos_cache.const_data_ptr<float>());
    const void* sin_pointer = trig_cache_is_half
                                  ? static_cast<const void*>(
                                        sin_cache.const_data_ptr<at::Half>())
                                  : static_cast<const void*>(
                                        sin_cache.const_data_ptr<float>());
    C10_CUDA_CHECK(launch_rope_kv_append(
        queries.const_data_ptr<at::Half>(),
        keys.const_data_ptr<at::Half>(),
        values.const_data_ptr<at::Half>(),
        cos_pointer,
        sin_pointer,
        trig_cache_is_half,
        position_ids.const_data_ptr<std::int64_t>(),
        slot_ids.const_data_ptr<std::int64_t>(),
        key_cache.mutable_data_ptr<at::Half>(),
        value_cache.mutable_data_ptr<at::Half>(),
        rotated_queries.mutable_data_ptr<at::Half>(),
        batch_size,
        heads,
        sequence_length,
        head_dim,
        cos_cache.size(0),
        key_cache.size(0),
        key_cache.size(2),
        start,
        queries.stride(0),
        queries.stride(1),
        queries.stride(2),
        keys.stride(0),
        keys.stride(1),
        keys.stride(2),
        values.stride(0),
        values.stride(1),
        values.stride(2),
        position_ids.stride(0),
        position_ids.stride(1),
        stream));
    return rotated_queries;
}

}  // namespace


TORCH_LIBRARY(nanoinfer, library) {
    library.def(
        "rope_kv_append(Tensor queries, Tensor keys, Tensor values, "
        "Tensor cos_cache, Tensor sin_cache, Tensor position_ids, "
        "Tensor(a!) key_cache, Tensor(b!) value_cache, Tensor slot_ids, "
        "int start) -> Tensor");
}

TORCH_LIBRARY_IMPL(nanoinfer, CUDA, library) {
    library.impl("rope_kv_append", &rope_kv_append_cuda);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {}
