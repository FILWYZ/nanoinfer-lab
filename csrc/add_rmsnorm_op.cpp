#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <cmath>
#include <cstdint>
#include <tuple>

#include "add_rmsnorm_kernel.h"


namespace {

std::tuple<at::Tensor, at::Tensor> add_rmsnorm_cuda(
    const at::Tensor& inputs,
    const at::Tensor& residual,
    const at::Tensor& weight,
    double eps) {
    TORCH_CHECK(inputs.is_cuda() && residual.is_cuda() && weight.is_cuda(),
                "Add RMSNorm tensors must be CUDA tensors");
    TORCH_CHECK(inputs.device() == residual.device() &&
                    inputs.device() == weight.device(),
                "Add RMSNorm tensors must share one CUDA device");
    TORCH_CHECK(inputs.scalar_type() == at::kHalf &&
                    residual.scalar_type() == at::kHalf &&
                    weight.scalar_type() == at::kHalf,
                "fused Add RMSNorm requires torch.float16 tensors");
    TORCH_CHECK(inputs.sizes() == residual.sizes() && inputs.numel() > 0,
                "Add RMSNorm inputs and residual must share a non-empty shape");
    TORCH_CHECK(weight.dim() == 1 && weight.numel() == inputs.size(-1),
                "Add RMSNorm weight must match the last dimension");
    TORCH_CHECK(inputs.is_contiguous() && residual.is_contiguous() &&
                    weight.is_contiguous(),
                "fused Add RMSNorm requires contiguous tensors");
    TORCH_CHECK(std::isfinite(eps) && eps > 0.0,
                "Add RMSNorm eps must be finite and greater than zero");

    const std::int64_t hidden_size = inputs.size(-1);
    const std::int64_t rows = inputs.numel() / hidden_size;
    c10::cuda::CUDAGuard device_guard(inputs.device());
    at::Tensor summed = at::empty(inputs.sizes(), inputs.options());
    at::Tensor normalized = at::empty(inputs.sizes(), inputs.options());
    const cudaStream_t stream =
        at::cuda::getCurrentCUDAStream(inputs.get_device());
    C10_CUDA_CHECK(launch_add_rmsnorm(
        inputs.const_data_ptr<at::Half>(),
        residual.const_data_ptr<at::Half>(),
        weight.const_data_ptr<at::Half>(),
        summed.mutable_data_ptr<at::Half>(),
        normalized.mutable_data_ptr<at::Half>(),
        rows,
        hidden_size,
        static_cast<float>(eps),
        stream));
    return {summed, normalized};
}

}  // namespace


TORCH_LIBRARY_FRAGMENT(nanoinfer, library) {
    library.def(
        "add_rmsnorm(Tensor inputs, Tensor residual, Tensor weight, float eps) "
        "-> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(nanoinfer, CUDA, library) {
    library.impl("add_rmsnorm", &add_rmsnorm_cuda);
}
