#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <cstdint>

#include "swiglu_kernel.h"


namespace {

at::Tensor swiglu_cuda(const at::Tensor& gate, const at::Tensor& up) {
    TORCH_CHECK(gate.is_cuda() && up.is_cuda(),
                "SwiGLU gate and up must be CUDA tensors");
    TORCH_CHECK(gate.device() == up.device(),
                "SwiGLU gate and up must share one CUDA device");
    TORCH_CHECK(gate.scalar_type() == at::kHalf && up.scalar_type() == at::kHalf,
                "fused SwiGLU requires torch.float16 gate and up tensors");
    TORCH_CHECK(gate.dim() == 3 && gate.sizes() == up.sizes() && gate.numel() > 0,
                "fused SwiGLU requires matching non-empty [B,T,I] tensors");
    TORCH_CHECK(gate.stride(2) == 1 && up.stride(2) == 1,
                "SwiGLU gate and up last dimensions must be contiguous");
    TORCH_CHECK(gate.stride(0) == gate.stride(1) * gate.size(1) &&
                    up.stride(0) == up.stride(1) * up.size(1),
                "SwiGLU leading rows must use a regular strided layout");

    const std::int64_t rows = gate.size(0) * gate.size(1);
    const std::int64_t width = gate.size(2);
    c10::cuda::CUDAGuard device_guard(gate.device());
    at::Tensor outputs = at::empty(gate.sizes(), gate.options());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(gate.get_device());
    C10_CUDA_CHECK(launch_swiglu(
        gate.const_data_ptr<at::Half>(),
        up.const_data_ptr<at::Half>(),
        outputs.mutable_data_ptr<at::Half>(),
        rows,
        width,
        gate.stride(1),
        up.stride(1),
        stream));
    return outputs;
}

}  // namespace


TORCH_LIBRARY_FRAGMENT(nanoinfer, library) {
    library.def("swiglu(Tensor gate, Tensor up) -> Tensor");
}

TORCH_LIBRARY_IMPL(nanoinfer, CUDA, library) {
    library.impl("swiglu", &swiglu_cuda);
}
