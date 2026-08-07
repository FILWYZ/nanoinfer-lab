#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <cmath>
#include <cstdint>

#include "rmsnorm_kernel.h"


namespace {

at::Tensor rmsnorm_cuda(
    const at::Tensor& inputs,
    const at::Tensor& weight,
    double eps) {
    TORCH_CHECK(inputs.is_cuda() && weight.is_cuda(),
                "RMSNorm inputs and weight must be CUDA tensors");
    TORCH_CHECK(inputs.device() == weight.device(),
                "RMSNorm inputs and weight must share one CUDA device");
    TORCH_CHECK(inputs.scalar_type() == at::kHalf &&
                    weight.scalar_type() == at::kHalf,
                "fused RMSNorm requires torch.float16 inputs and weight");
    TORCH_CHECK(inputs.dim() >= 1 && inputs.numel() > 0,
                "RMSNorm inputs must be non-empty");
    TORCH_CHECK(weight.dim() == 1 && weight.numel() == inputs.size(-1),
                "RMSNorm weight must match the input last dimension");
    TORCH_CHECK(inputs.is_contiguous() && weight.is_contiguous(),
                "fused RMSNorm requires contiguous inputs and weight");
    TORCH_CHECK(std::isfinite(eps) && eps > 0.0,
                "RMSNorm eps must be finite and greater than zero");

    const std::int64_t hidden_size = inputs.size(-1);
    TORCH_CHECK(inputs.numel() % hidden_size == 0,
                "RMSNorm input size must be divisible by hidden size");
    const std::int64_t rows = inputs.numel() / hidden_size;
    c10::cuda::CUDAGuard device_guard(inputs.device());
    at::Tensor outputs = at::empty(inputs.sizes(), inputs.options());
    const cudaStream_t stream =
        at::cuda::getCurrentCUDAStream(inputs.get_device());
    C10_CUDA_CHECK(launch_rmsnorm(
        inputs.const_data_ptr<at::Half>(),
        weight.const_data_ptr<at::Half>(),
        outputs.mutable_data_ptr<at::Half>(),
        rows,
        hidden_size,
        static_cast<float>(eps),
        stream));
    return outputs;
}

}  // namespace


TORCH_LIBRARY_FRAGMENT(nanoinfer, library) {
    library.def("rmsnorm(Tensor inputs, Tensor weight, float eps) -> Tensor");
}

TORCH_LIBRARY_IMPL(nanoinfer, CUDA, library) {
    library.impl("rmsnorm", &rmsnorm_cuda);
}
