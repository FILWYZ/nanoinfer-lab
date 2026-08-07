"""Shared rotary-position reference operations."""

from __future__ import annotations

import torch


def build_rope_cache(
    max_position_embeddings: int,
    head_dim: int,
    rope_theta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    pair_dimensions = torch.arange(0, head_dim, 2, dtype=torch.float32)
    inverse_frequencies = float(rope_theta) ** (-pair_dimensions / head_dim)
    positions = torch.arange(max_position_embeddings, dtype=torch.float32)
    angles = torch.outer(positions, inverse_frequencies)
    return angles.cos(), angles.sin()


def apply_rope(
    queries: torch.Tensor,
    keys: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    position_ids: torch.Tensor | None,
    *,
    style: str = "interleaved",
) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size, _, sequence_length, head_dim = queries.shape
    if keys.shape[0] != batch_size or keys.shape[-2:] != (
        sequence_length,
        head_dim,
    ):
        raise ValueError("queries and keys must agree in B, T, and D")
    if position_ids is None:
        position_ids = torch.arange(sequence_length, device=queries.device)
    if position_ids.device != queries.device:
        raise ValueError("position_ids and Q/K must share a device")
    if position_ids.ndim == 1:
        if tuple(position_ids.shape) != (sequence_length,):
            raise ValueError("rank-1 position_ids must have shape [T]")
        selected_shape = (1, 1, sequence_length, head_dim // 2)
    elif position_ids.ndim == 2:
        if tuple(position_ids.shape) != (batch_size, sequence_length):
            raise ValueError("rank-2 position_ids must have shape [B,T]")
        selected_shape = (batch_size, 1, sequence_length, head_dim // 2)
    else:
        raise ValueError("position_ids must have rank 1 or 2")
    if position_ids.dtype not in {
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    }:
        raise TypeError("position_ids must have an integer dtype")
    flat_positions = position_ids.reshape(-1).to(dtype=torch.long)
    if flat_positions.numel() > 0:
        minimum = int(flat_positions.min().item())
        maximum = int(flat_positions.max().item())
        if minimum < 0 or maximum >= cos_cache.shape[0]:
            raise ValueError("position_ids exceed the RoPE cache")

    selected_cos = cos_cache.index_select(0, flat_positions).reshape(selected_shape)
    selected_sin = sin_cache.index_select(0, flat_positions).reshape(selected_shape)
    input_dtype = queries.dtype
    compute_dtype = (
        torch.float32
        if input_dtype in (torch.float16, torch.bfloat16)
        else input_dtype
    )
    selected_cos = selected_cos.to(dtype=compute_dtype)
    selected_sin = selected_sin.to(dtype=compute_dtype)

    if style not in {"interleaved", "half"}:
        raise ValueError("RoPE style must be 'interleaved' or 'half'")

    def rotate(values: torch.Tensor) -> torch.Tensor:
        values = values.to(dtype=compute_dtype)
        if style == "interleaved":
            first = values[..., 0::2]
            second = values[..., 1::2]
            rotated_first = first * selected_cos - second * selected_sin
            rotated_second = first * selected_sin + second * selected_cos
            return torch.stack(
                (rotated_first, rotated_second),
                dim=-1,
            ).flatten(-2)
        first, second = values.chunk(2, dim=-1)
        repeated_cos = torch.cat((selected_cos, selected_cos), dim=-1)
        repeated_sin = torch.cat((selected_sin, selected_sin), dim=-1)
        rotated_half = torch.cat((-second, first), dim=-1)
        return values * repeated_cos + rotated_half * repeated_sin

    return rotate(queries).to(input_dtype), rotate(keys).to(input_dtype)
