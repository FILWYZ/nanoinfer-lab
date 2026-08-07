"""Reference contracts for operations that will receive fused CUDA kernels."""

from __future__ import annotations

import math
import os

import torch

from .rope import apply_rope


try:
    from . import _C  # noqa: F401
except ImportError:
    _CUDA_EXTENSION_AVAILABLE = False
else:
    _CUDA_EXTENSION_AVAILABLE = True


_FUSED_RMSNORM_DISABLED = os.environ.get(
    "NANOINFER_DISABLE_FUSED_RMSNORM",
    "0",
) == "1"
_FUSED_SWIGLU_DISABLED = os.environ.get(
    "NANOINFER_DISABLE_FUSED_SWIGLU",
    "0",
) == "1"
_FUSED_ADD_RMSNORM_DISABLED = os.environ.get(
    "NANOINFER_DISABLE_FUSED_ADD_RMSNORM",
    "0",
) == "1"


if _CUDA_EXTENSION_AVAILABLE:

    @torch.library.register_fake("nanoinfer::rope_kv_append")
    def _rope_kv_append_fake(
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        cos_cache: torch.Tensor,
        sin_cache: torch.Tensor,
        position_ids: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        slot_ids: torch.Tensor,
        start: int,
    ) -> torch.Tensor:
        torch._check(queries.dim() == 4)
        torch._check(queries.size() == keys.size())
        torch._check(queries.size() == values.size())
        torch._check(key_cache.dim() == 4)
        torch._check(key_cache.size() == value_cache.size())
        torch._check(position_ids.dim() == 2)
        torch._check(slot_ids.dim() == 1)
        torch._check(start >= 0)
        return torch.empty_like(queries, memory_format=torch.contiguous_format)


    @torch.library.register_fake("nanoinfer::rmsnorm")
    def _rmsnorm_fake(
        inputs: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        torch._check(inputs.dim() >= 1)
        torch._check(inputs.numel() > 0)
        torch._check(weight.dim() == 1)
        torch._check(weight.numel() == inputs.size(-1))
        torch._check(eps > 0.0)
        return torch.empty_like(inputs, memory_format=torch.contiguous_format)


    @torch.library.register_fake("nanoinfer::swiglu")
    def _swiglu_fake(
        gate: torch.Tensor,
        up: torch.Tensor,
    ) -> torch.Tensor:
        torch._check(gate.dim() == 3)
        torch._check(gate.size() == up.size())
        torch._check(gate.numel() > 0)
        return torch.empty_like(gate, memory_format=torch.contiguous_format)


    @torch.library.register_fake("nanoinfer::add_rmsnorm")
    def _add_rmsnorm_fake(
        inputs: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        torch._check(inputs.dim() >= 1)
        torch._check(inputs.size() == residual.size())
        torch._check(inputs.numel() > 0)
        torch._check(weight.dim() == 1)
        torch._check(weight.numel() == inputs.size(-1))
        torch._check(eps > 0.0)
        return (
            torch.empty_like(inputs, memory_format=torch.contiguous_format),
            torch.empty_like(inputs, memory_format=torch.contiguous_format),
        )


def cuda_extension_available() -> bool:
    return _CUDA_EXTENSION_AVAILABLE


def rmsnorm_cuda_enabled() -> bool:
    """Return the process-level RMSNorm fast-path state for reproducible A/B."""

    return _CUDA_EXTENSION_AVAILABLE and not _FUSED_RMSNORM_DISABLED


def swiglu_cuda_enabled() -> bool:
    """Return the process-level SwiGLU fast-path state for reproducible A/B."""

    return _CUDA_EXTENSION_AVAILABLE and not _FUSED_SWIGLU_DISABLED


def add_rmsnorm_cuda_enabled() -> bool:
    """Return the process-level Add+RMSNorm fast-path state for A/B tests."""

    return _CUDA_EXTENSION_AVAILABLE and not _FUSED_ADD_RMSNORM_DISABLED


def _validate_rmsnorm_inputs(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> None:
    if not isinstance(inputs, torch.Tensor) or not isinstance(weight, torch.Tensor):
        raise TypeError("RMSNorm inputs and weight must be torch.Tensor instances")
    if inputs.ndim < 1 or inputs.numel() == 0:
        raise ValueError("RMSNorm inputs must be non-empty with rank >= 1")
    if weight.ndim != 1 or weight.numel() != inputs.shape[-1]:
        raise ValueError("RMSNorm weight must match the input last dimension")
    if not inputs.is_floating_point() or not weight.is_floating_point():
        raise TypeError("RMSNorm inputs and weight must use floating-point dtypes")
    if inputs.device != weight.device:
        raise ValueError("RMSNorm inputs and weight must share a device")
    if not isinstance(eps, (int, float)) or isinstance(eps, bool):
        raise TypeError("RMSNorm eps must be a real number")
    if not math.isfinite(float(eps)) or float(eps) <= 0.0:
        raise ValueError("RMSNorm eps must be finite and greater than zero")


def rmsnorm_reference(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Auditable RMSNorm reference with FP32 low-precision accumulation."""

    _validate_rmsnorm_inputs(inputs, weight, eps)
    input_dtype = inputs.dtype
    compute_dtype = (
        torch.float32
        if input_dtype in (torch.float16, torch.bfloat16)
        else input_dtype
    )
    values = inputs.to(dtype=compute_dtype)
    scale = weight.to(dtype=compute_dtype)
    mean_square = values.square().mean(dim=-1, keepdim=True)
    outputs = values * torch.rsqrt(mean_square + float(eps)) * scale
    return outputs.to(dtype=input_dtype)


def rmsnorm(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Dispatch contiguous CUDA FP16 RMSNorm or use the reference fallback."""

    _validate_rmsnorm_inputs(inputs, weight, eps)
    if (
        rmsnorm_cuda_enabled()
        and inputs.device.type == "cuda"
        and inputs.dtype == torch.float16
        and weight.dtype == torch.float16
        and inputs.is_contiguous()
        and weight.is_contiguous()
    ):
        return torch.ops.nanoinfer.rmsnorm.default(inputs, weight, float(eps))
    return rmsnorm_reference(inputs, weight, eps)


def _validate_add_rmsnorm_inputs(
    inputs: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> None:
    if not isinstance(inputs, torch.Tensor) or not isinstance(residual, torch.Tensor):
        raise TypeError("Add RMSNorm inputs and residual must be torch.Tensor instances")
    if inputs.shape != residual.shape or inputs.ndim < 1 or inputs.numel() == 0:
        raise ValueError("Add RMSNorm inputs and residual must share a non-empty shape")
    if inputs.device != residual.device or inputs.dtype != residual.dtype:
        raise ValueError("Add RMSNorm inputs and residual must share device and dtype")
    _validate_rmsnorm_inputs(inputs, weight, eps)


def add_rmsnorm_reference(
    inputs: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Residual add followed by RMSNorm, preserving the model operation order."""

    _validate_add_rmsnorm_inputs(inputs, residual, weight, eps)
    summed = inputs + residual
    return summed, rmsnorm_reference(summed, weight, eps)


def add_rmsnorm(
    inputs: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch fused Add+RMSNorm or preserve the existing unfused fast paths."""

    _validate_add_rmsnorm_inputs(inputs, residual, weight, eps)
    if (
        add_rmsnorm_cuda_enabled()
        and inputs.device.type == "cuda"
        and inputs.dtype == torch.float16
        and weight.dtype == torch.float16
        and inputs.is_contiguous()
        and residual.is_contiguous()
        and weight.is_contiguous()
    ):
        return torch.ops.nanoinfer.add_rmsnorm.default(
            inputs,
            residual,
            weight,
            float(eps),
        )
    summed = inputs + residual
    return summed, rmsnorm(summed, weight, eps)


def _validate_swiglu_inputs(gate: torch.Tensor, up: torch.Tensor) -> None:
    if not isinstance(gate, torch.Tensor) or not isinstance(up, torch.Tensor):
        raise TypeError("SwiGLU gate and up must be torch.Tensor instances")
    if gate.shape != up.shape or gate.ndim < 1 or gate.numel() == 0:
        raise ValueError("SwiGLU gate and up must have the same non-empty shape")
    if not gate.is_floating_point() or not up.is_floating_point():
        raise TypeError("SwiGLU gate and up must use floating-point dtypes")
    if gate.device != up.device or gate.dtype != up.dtype:
        raise ValueError("SwiGLU gate and up must share device and dtype")


def swiglu_reference(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Auditable SwiGLU reference matching the model's FP16 operation order."""

    _validate_swiglu_inputs(gate, up)
    return torch.nn.functional.silu(gate) * up


def _swiglu_fast_layout(tensor: torch.Tensor) -> bool:
    return (
        tensor.ndim == 3
        and tensor.stride(2) == 1
        and tensor.stride(0) == tensor.stride(1) * tensor.shape[1]
    )


def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Dispatch regular-strided CUDA FP16 SwiGLU or use the reference fallback."""

    _validate_swiglu_inputs(gate, up)
    if (
        swiglu_cuda_enabled()
        and gate.device.type == "cuda"
        and gate.dtype == torch.float16
        and _swiglu_fast_layout(gate)
        and _swiglu_fast_layout(up)
    ):
        return torch.ops.nanoinfer.swiglu.default(gate, up)
    return swiglu_reference(gate, up)


def rope_kv_append_reference(
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    position_ids: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_ids: tuple[int, ...],
    *,
    start: int,
    rope_style: str = "interleaved",
) -> torch.Tensor:
    """Rotate Q/K and append rotated K plus V into one physical cache layer.

    This function defines the observable contract for the fused CUDA operator.
    It writes physical cache storage but does not commit logical cache lengths;
    the caller commits only after every Transformer layer succeeds.
    """

    if queries.ndim != 4 or keys.ndim != 4 or values.shape != keys.shape:
        raise ValueError("Q must be [B,Hq,T,D] and K/V must be [B,Hkv,T,D]")
    batch_size, query_heads, sequence_length, head_dim = queries.shape
    if keys.shape[0] != batch_size or keys.shape[2:] != (
        sequence_length,
        head_dim,
    ):
        raise ValueError("Q and K/V must agree in B, T, and D")
    kv_heads = keys.shape[1]
    if len(slot_ids) != batch_size:
        raise ValueError("one slot id is required for every batch row")
    if len(set(slot_ids)) != len(slot_ids):
        raise ValueError("slot ids must be unique")
    if position_ids.shape != (batch_size, sequence_length):
        raise ValueError("position_ids must have shape [B,T]")
    if type(start) is not int or start < 0:
        raise ValueError("start must be a non-negative int")
    expected_positions = torch.arange(
        start,
        start + sequence_length,
        device=position_ids.device,
        dtype=position_ids.dtype,
    ).expand(batch_size, -1)
    # Comparing CUDA tensor values here would force one host/device
    # synchronization per Transformer layer. NanoInfer constructs these
    # positions internally, so the hot CUDA path validates structure while
    # the CPU reference test additionally validates values.
    if position_ids.device.type == "cpu" and not torch.equal(
        position_ids,
        expected_positions,
    ):
        raise ValueError("position_ids must be consecutive and begin at start")
    if key_cache.shape != value_cache.shape or key_cache.ndim != 4:
        raise ValueError("layer K/V caches must share shape [slots,H,Tmax,D]")
    for slot_id in slot_ids:
        if type(slot_id) is not int or not 0 <= slot_id < key_cache.shape[0]:
            raise IndexError(f"cache slot out of range: {slot_id}")
    if tuple(key_cache.shape[1::2]) != (kv_heads, head_dim):
        raise ValueError("layer cache head layout does not match K/V")
    if query_heads % kv_heads != 0:
        raise ValueError("query head count must be divisible by K/V head count")
    end = start + sequence_length
    if end > key_cache.shape[2]:
        raise RuntimeError("KV append exceeds layer cache capacity")
    tensors = (
        queries,
        keys,
        values,
        cos_cache,
        sin_cache,
        position_ids,
        key_cache,
        value_cache,
    )
    if any(tensor.device != queries.device for tensor in tensors):
        raise ValueError("all RoPE/KV append tensors must share a device")
    if keys.dtype != queries.dtype or values.dtype != queries.dtype:
        raise ValueError("Q/K/V must share a dtype")
    if key_cache.dtype != queries.dtype or value_cache.dtype != queries.dtype:
        raise ValueError("Q/K/V and layer caches must share a dtype")

    rotated_queries, rotated_keys = apply_rope(
        queries,
        keys,
        cos_cache,
        sin_cache,
        position_ids,
        style=rope_style,
    )
    first_slot = slot_ids[0]
    contiguous = slot_ids == tuple(range(first_slot, first_slot + batch_size))
    with torch.no_grad():
        if contiguous:
            key_target = key_cache.narrow(0, first_slot, batch_size).narrow(
                2,
                start,
                sequence_length,
            )
            value_target = value_cache.narrow(0, first_slot, batch_size).narrow(
                2,
                start,
                sequence_length,
            )
            key_target.copy_(rotated_keys)
            value_target.copy_(values)
        else:
            for batch_index, slot_id in enumerate(slot_ids):
                key_cache[slot_id, :, start:end, :].copy_(
                    rotated_keys[batch_index]
                )
                value_cache[slot_id, :, start:end, :].copy_(values[batch_index])
    return rotated_queries


def rope_kv_append(
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    position_ids: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_ids: tuple[int, ...],
    *,
    start: int,
    slot_indices: torch.Tensor | None = None,
    rope_style: str = "interleaved",
) -> torch.Tensor:
    """Dispatch to fused FP16 CUDA or the auditable PyTorch reference."""

    if (
        _CUDA_EXTENSION_AVAILABLE
        and queries.device.type == "cuda"
        and queries.dtype == torch.float16
        and queries.shape == keys.shape == values.shape
        and rope_style == "interleaved"
    ):
        slot_tensor = slot_indices
        if slot_tensor is None:
            slot_tensor = torch.tensor(
                slot_ids,
                device=queries.device,
                dtype=torch.long,
            )
        return torch.ops.nanoinfer.rope_kv_append.default(
            queries,
            keys,
            values,
            cos_cache,
            sin_cache,
            position_ids,
            key_cache,
            value_cache,
            slot_tensor,
            start,
        )
    return rope_kv_append_reference(
        queries,
        keys,
        values,
        cos_cache,
        sin_cache,
        position_ids,
        key_cache,
        value_cache,
        slot_ids,
        start=start,
        rope_style=rope_style,
    )
