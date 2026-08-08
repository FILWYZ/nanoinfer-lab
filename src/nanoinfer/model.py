"""Independent PyTorch reference model used by the NanoInfer baseline."""

from __future__ import annotations

import math
import os

import torch
from torch import nn
from torch.nn import functional as F

from .cache import KVCacheBackend
from .config import ModelConfig
from .ops import add_rmsnorm, rmsnorm, swiglu
from .rope import apply_rope, build_rope_cache

_CACHED_SDPA_MASK_FAST_PATH_ENABLED = os.environ.get(
    "NANOINFER_DISABLE_SDPA_MASK_FAST_PATH",
    "0",
) != "1"
_DEFERRED_RESIDUAL_ENABLED = os.environ.get(
    "NANOINFER_DISABLE_DEFERRED_RESIDUAL",
    "0",
) != "1"


def cached_sdpa_mask_fast_path_enabled() -> bool:
    """Expose the process-level mask specialization state for benchmark artifacts."""

    return _CACHED_SDPA_MASK_FAST_PATH_ENABLED


def deferred_residual_enabled() -> bool:
    """Expose cross-layer residual scheduling state for reproducible A/B."""

    return _DEFERRED_RESIDUAL_ENABLED


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if not isinstance(inputs, torch.Tensor):
            raise TypeError("inputs must be a torch.Tensor")
        if inputs.ndim < 1 or inputs.shape[-1] != self.hidden_size:
            raise ValueError(
                "RMSNorm input last dimension must equal hidden_size, "
                f"got shape={tuple(inputs.shape)}, hidden_size={self.hidden_size}"
            )
        if not inputs.is_floating_point():
            raise TypeError("RMSNorm inputs must have a floating-point dtype")
        if inputs.device != self.weight.device:
            raise ValueError("RMSNorm inputs and weight must share a device")

        return rmsnorm(inputs, self.weight, self.eps)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.query_projection_size = config.query_projection_size
        self.key_value_projection_size = config.key_value_projection_size
        self.num_key_value_groups = self.num_heads // self.num_kv_heads
        self.rope_style = config.rope_style
        self.max_position_embeddings = config.max_position_embeddings
        self.qkv_proj = nn.Linear(
            config.hidden_size,
            self.query_projection_size + 2 * self.key_value_projection_size,
            bias=config.attention_bias,
        )
        self.output_proj = nn.Linear(
            self.query_projection_size,
            config.hidden_size,
            bias=False,
        )
        self.query_norm = (
            RMSNorm(config.head_dim, config.rms_norm_eps)
            if config.qk_norm
            else None
        )
        self.key_norm = (
            RMSNorm(config.head_dim, config.rms_norm_eps)
            if config.qk_norm
            else None
        )
        cos_cache, sin_cache = build_rope_cache(
            config.max_position_embeddings,
            config.head_dim,
            config.rope_theta,
        )
        self.register_buffer("cos_cache", cos_cache, persistent=False)
        self.register_buffer("sin_cache", sin_cache, persistent=False)

    def _split_heads(
        self,
        values: torch.Tensor,
        num_heads: int,
    ) -> torch.Tensor:
        batch_size, sequence_length, projection_size = values.shape
        if projection_size != num_heads * self.head_dim:
            raise RuntimeError("projection produced an invalid head dimension")
        return values.reshape(
            batch_size,
            sequence_length,
            num_heads,
            self.head_dim,
        ).transpose(1, 2)

    def _expand_kv_heads(self, values: torch.Tensor) -> torch.Tensor:
        if values.shape[1] != self.num_kv_heads:
            raise RuntimeError("K/V tensor has an invalid head count")
        if self.num_key_value_groups == 1:
            return values
        return values.repeat_interleave(self.num_key_value_groups, dim=1)

    def _merge_heads(self, values: torch.Tensor) -> torch.Tensor:
        batch_size, heads, sequence_length, head_dim = values.shape
        if (heads, head_dim) != (self.num_heads, self.head_dim):
            raise RuntimeError("attention context has an invalid head layout")
        return values.transpose(1, 2).contiguous().view(
            batch_size,
            sequence_length,
            self.query_projection_size,
        )

    def _eager_attention(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> torch.Tensor:
        keys = self._expand_kv_heads(keys)
        values = self._expand_kv_heads(values)
        input_dtype = queries.dtype
        compute_dtype = (
            torch.float32
            if input_dtype in (torch.float16, torch.bfloat16)
            else input_dtype
        )
        scores = torch.matmul(
            queries.to(compute_dtype),
            keys.to(compute_dtype).transpose(-2, -1),
        )
        scores = scores * (1.0 / math.sqrt(self.head_dim))
        sequence_length = queries.shape[-2]
        causal_mask = torch.ones(
            sequence_length,
            sequence_length,
            device=queries.device,
            dtype=torch.bool,
        ).tril()
        probabilities = torch.softmax(
            scores.masked_fill(~causal_mask, float("-inf")),
            dim=-1,
        )
        return torch.matmul(probabilities.to(values.dtype), values)

    def _attention_with_absolute_mask(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        query_positions: torch.Tensor,
        key_positions: torch.Tensor | None,
        *,
        implementation: str,
    ) -> torch.Tensor:
        keys = self._expand_kv_heads(keys)
        values = self._expand_kv_heads(values)
        if implementation == "sdpa" and _CACHED_SDPA_MASK_FAST_PATH_ENABLED:
            query_length = queries.shape[-2]
            key_length = keys.shape[-2]
            if query_length == key_length:
                # Cached Prefill starts at position zero, so the standard square
                # causal layout is exact and avoids materializing a boolean mask.
                return F.scaled_dot_product_attention(
                    queries,
                    keys,
                    values,
                    dropout_p=0.0,
                    is_causal=True,
                )
            if query_length == 1:
                # A single appended Decode query is the final absolute position;
                # every staged cache key is historical or current and is visible.
                return F.scaled_dot_product_attention(
                    queries,
                    keys,
                    values,
                    dropout_p=0.0,
                    is_causal=False,
                )
            if key_positions is None:
                raise RuntimeError("absolute SDPA mask requires key positions")
            mask = (
                key_positions[:, None, None, :]
                <= query_positions[:, None, :, None]
            )
            return F.scaled_dot_product_attention(
                queries,
                keys,
                values,
                attn_mask=mask,
                dropout_p=0.0,
                is_causal=False,
            )
        if key_positions is None:
            raise RuntimeError("eager cached attention requires key positions")
        mask = key_positions[:, None, None, :] <= query_positions[:, None, :, None]
        input_dtype = queries.dtype
        compute_dtype = (
            torch.float32
            if input_dtype in (torch.float16, torch.bfloat16)
            else input_dtype
        )
        scores = torch.matmul(
            queries.to(compute_dtype),
            keys.to(compute_dtype).transpose(-2, -1),
        )
        scores = scores * (1.0 / math.sqrt(self.head_dim))
        scores = scores.masked_fill(~mask, float("-inf"))
        probabilities = torch.softmax(scores, dim=-1)
        return torch.matmul(probabilities.to(values.dtype), values)

    def forward(
        self,
        inputs: torch.Tensor,
        position_ids: torch.Tensor | None,
        *,
        implementation: str,
    ) -> torch.Tensor:
        if inputs.ndim != 3 or inputs.shape[-1] != self.hidden_size:
            raise ValueError("attention inputs must have shape [B,T,C]")
        if inputs.shape[1] <= 0:
            raise ValueError("sequence length must be greater than 0")
        if inputs.shape[1] > self.max_position_embeddings:
            raise ValueError("sequence length exceeds model position capacity")
        if implementation not in {"eager", "sdpa"}:
            raise ValueError("implementation must be 'eager' or 'sdpa'")

        queries, keys, values = self.qkv_proj(inputs).split(
            (
                self.query_projection_size,
                self.key_value_projection_size,
                self.key_value_projection_size,
            ),
            dim=-1,
        )
        queries = self._split_heads(queries, self.num_heads)
        keys = self._split_heads(keys, self.num_kv_heads)
        values = self._split_heads(values, self.num_kv_heads)
        if self.query_norm is not None:
            queries = self.query_norm(queries)
        if self.key_norm is not None:
            keys = self.key_norm(keys)
        queries, keys = apply_rope(
            queries,
            keys,
            self.cos_cache,
            self.sin_cache,
            position_ids,
            style=self.rope_style,
        )
        if implementation == "eager":
            context = self._eager_attention(queries, keys, values)
        else:
            context = F.scaled_dot_product_attention(
                queries,
                self._expand_kv_heads(keys),
                self._expand_kv_heads(values),
                dropout_p=0.0,
                is_causal=True,
            )
        return self.output_proj(self._merge_heads(context))

    def forward_cached(
        self,
        inputs: torch.Tensor,
        position_ids: torch.Tensor,
        cache: KVCacheBackend,
        layer_index: int,
        slot_ids: tuple[int, ...],
        slot_indices: torch.Tensor,
        past_length: int,
        key_positions: torch.Tensor | None,
        *,
        implementation: str,
    ) -> torch.Tensor:
        if implementation not in {"eager", "sdpa"}:
            raise ValueError("implementation must be 'eager' or 'sdpa'")
        if not isinstance(cache, KVCacheBackend):
            raise TypeError("cache must implement KVCacheBackend")
        batch_size, _, hidden_size = inputs.shape
        if hidden_size != self.hidden_size:
            raise ValueError("cached attention inputs must have shape [B,T,C]")
        if len(slot_ids) != batch_size:
            raise ValueError("one cache slot is required per batch row")

        queries, new_keys, new_values = self.qkv_proj(inputs).split(
            (
                self.query_projection_size,
                self.key_value_projection_size,
                self.key_value_projection_size,
            ),
            dim=-1,
        )
        queries = self._split_heads(queries, self.num_heads)
        new_keys = self._split_heads(new_keys, self.num_kv_heads)
        new_values = self._split_heads(new_values, self.num_kv_heads)
        if self.query_norm is not None:
            queries = self.query_norm(queries)
        if self.key_norm is not None:
            new_keys = self.key_norm(new_keys)
        queries, all_keys, all_values = cache.stage_rotated_layer(
            layer_index,
            slot_ids,
            expected_start=past_length,
            queries=queries,
            keys=new_keys,
            values=new_values,
            cos_cache=self.cos_cache,
            sin_cache=self.sin_cache,
            position_ids=position_ids,
            slot_indices=slot_indices,
            rope_style=self.rope_style,
        )
        context = self._attention_with_absolute_mask(
            queries,
            all_keys,
            all_values,
            position_ids.to(dtype=torch.long),
            key_positions,
            implementation=implementation,
        )
        outputs = self.output_proj(self._merge_heads(context))
        return outputs


class SwiGLUMLP(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.gate_up_proj = nn.Linear(
            config.hidden_size,
            2 * config.intermediate_size,
            bias=False,
        )
        self.down_proj = nn.Linear(
            config.intermediate_size,
            config.hidden_size,
            bias=False,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up_proj(inputs).chunk(2, dim=-1)
        return self.down_proj(swiglu(gate, up))


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attention = CausalSelfAttention(config)
        self.mlp_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = SwiGLUMLP(config)

    def forward(
        self,
        inputs: torch.Tensor,
        position_ids: torch.Tensor | None,
        *,
        attention_backend: str,
    ) -> torch.Tensor:
        hidden, mlp_output = self.forward_deferred(
            inputs,
            self.attention_norm(inputs),
            position_ids,
            attention_backend=attention_backend,
        )
        return hidden + mlp_output

    def forward_deferred(
        self,
        inputs: torch.Tensor,
        attention_inputs: torch.Tensor,
        position_ids: torch.Tensor | None,
        *,
        attention_backend: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the MLP residual separately so the next norm can fuse its add."""

        attention_output = self.attention(
            attention_inputs,
            position_ids,
            implementation=attention_backend,
        )
        hidden, mlp_inputs = add_rmsnorm(
            inputs,
            attention_output,
            self.mlp_norm.weight,
            self.mlp_norm.eps,
        )
        return hidden, self.mlp(mlp_inputs)

    def forward_cached(
        self,
        inputs: torch.Tensor,
        position_ids: torch.Tensor,
        cache: KVCacheBackend,
        layer_index: int,
        slot_ids: tuple[int, ...],
        slot_indices: torch.Tensor,
        past_length: int,
        key_positions: torch.Tensor | None,
        *,
        attention_backend: str,
    ) -> torch.Tensor:
        hidden, mlp_output = self.forward_cached_deferred(
            inputs,
            self.attention_norm(inputs),
            position_ids,
            cache,
            layer_index,
            slot_ids,
            slot_indices,
            past_length,
            key_positions,
            attention_backend=attention_backend,
        )
        return hidden + mlp_output

    def forward_cached_deferred(
        self,
        inputs: torch.Tensor,
        attention_inputs: torch.Tensor,
        position_ids: torch.Tensor,
        cache: KVCacheBackend,
        layer_index: int,
        slot_ids: tuple[int, ...],
        slot_indices: torch.Tensor,
        past_length: int,
        key_positions: torch.Tensor | None,
        *,
        attention_backend: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Cached block with its final residual add deferred to the consumer."""

        attention_output = self.attention.forward_cached(
            attention_inputs,
            position_ids,
            cache,
            layer_index,
            slot_ids,
            slot_indices,
            past_length,
            key_positions,
            implementation=attention_backend,
        )
        hidden, mlp_inputs = add_rmsnorm(
            inputs,
            attention_output,
            self.mlp_norm.weight,
            self.mlp_norm.eps,
        )
        return hidden, self.mlp(mlp_inputs)


class NanoInferModel(nn.Module):
    """Full-prefix inference-only model; no KV cache is present in P0.1."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if not isinstance(config, ModelConfig):
            raise TypeError("config must be a ModelConfig")
        config.validate_structure()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.num_hidden_layers)]
        )
        self.final_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.token_embedding.weight

    def forward_full_prefix(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        *,
        attention_backend: str = "eager",
    ) -> torch.Tensor:
        batch_size, sequence_length = self._validate_input_ids(input_ids)

        hidden = self.token_embedding(input_ids)
        if _DEFERRED_RESIDUAL_ENABLED:
            pending_residual: torch.Tensor | None = None
            for layer in self.layers:
                if pending_residual is None:
                    layer_inputs = hidden
                    attention_inputs = layer.attention_norm(hidden)
                else:
                    layer_inputs, attention_inputs = add_rmsnorm(
                        hidden,
                        pending_residual,
                        layer.attention_norm.weight,
                        layer.attention_norm.eps,
                    )
                hidden, pending_residual = layer.forward_deferred(
                    layer_inputs,
                    attention_inputs,
                    position_ids,
                    attention_backend=attention_backend,
                )
            if pending_residual is None:
                raise RuntimeError("model must contain at least one Transformer layer")
            _, final_inputs = add_rmsnorm(
                hidden,
                pending_residual,
                self.final_norm.weight,
                self.final_norm.eps,
            )
        else:
            for layer in self.layers:
                hidden = layer(
                    hidden,
                    position_ids,
                    attention_backend=attention_backend,
                )
            final_inputs = self.final_norm(hidden)
        logits = self.lm_head(final_inputs)
        expected = (batch_size, sequence_length, self.config.vocab_size)
        if tuple(logits.shape) != expected:
            raise RuntimeError(
                f"logits shape mismatch: got {tuple(logits.shape)}, expected {expected}"
            )
        return logits

    def forward_with_cache(
        self,
        input_ids: torch.Tensor,
        cache: KVCacheBackend,
        slot_ids: tuple[int, ...],
        *,
        attention_backend: str,
        validate_token_values: bool = True,
        last_token_only: bool = False,
    ) -> torch.Tensor:
        if not isinstance(cache, KVCacheBackend):
            raise TypeError("cache must implement KVCacheBackend")
        if type(last_token_only) is not bool:
            raise TypeError("last_token_only must be a bool")
        batch_size, sequence_length = self._validate_input_ids(
            input_ids,
            validate_token_values=validate_token_values,
        )
        if len(slot_ids) != batch_size:
            raise ValueError("one cache slot is required per batch row")
        past_length = cache.common_length(slot_ids)
        if past_length + sequence_length > self.config.max_position_embeddings:
            raise ValueError("cached forward exceeds model position capacity")
        position_ids = cache.position_tensor(
            start=past_length,
            length=sequence_length,
            batch_size=batch_size,
        )
        structural_sdpa_mask = (
            attention_backend == "sdpa"
            and _CACHED_SDPA_MASK_FAST_PATH_ENABLED
            and (past_length == 0 or sequence_length == 1)
        )
        key_positions = (
            None
            if structural_sdpa_mask
            else cache.position_tensor(
                start=0,
                length=past_length + sequence_length,
                batch_size=batch_size,
            )
        )
        slot_indices = cache.slot_index_tensor(slot_ids)

        try:
            hidden = self.token_embedding(input_ids)
            if _DEFERRED_RESIDUAL_ENABLED:
                pending_residual = None
                for layer_index, layer in enumerate(self.layers):
                    if pending_residual is None:
                        layer_inputs = hidden
                        attention_inputs = layer.attention_norm(hidden)
                    else:
                        layer_inputs, attention_inputs = add_rmsnorm(
                            hidden,
                            pending_residual,
                            layer.attention_norm.weight,
                            layer.attention_norm.eps,
                        )
                    hidden, pending_residual = layer.forward_cached_deferred(
                        layer_inputs,
                        attention_inputs,
                        position_ids,
                        cache,
                        layer_index,
                        slot_ids,
                        slot_indices,
                        past_length,
                        key_positions,
                        attention_backend=attention_backend,
                    )
                if pending_residual is None:
                    raise RuntimeError("model must contain at least one Transformer layer")
                final_hidden = hidden[:, -1:, :] if last_token_only else hidden
                final_residual = (
                    pending_residual[:, -1:, :]
                    if last_token_only
                    else pending_residual
                )
                _, final_inputs = add_rmsnorm(
                    final_hidden,
                    final_residual,
                    self.final_norm.weight,
                    self.final_norm.eps,
                )
            else:
                for layer_index, layer in enumerate(self.layers):
                    hidden = layer.forward_cached(
                        hidden,
                        position_ids,
                        cache,
                        layer_index,
                        slot_ids,
                        slot_indices,
                        past_length,
                        key_positions,
                        attention_backend=attention_backend,
                    )
                final_inputs = self.final_norm(
                    hidden[:, -1:, :] if last_token_only else hidden
                )
            logits = self.lm_head(final_inputs)
            cache.commit_append(
                slot_ids,
                expected_start=past_length,
                append_length=sequence_length,
            )
            return logits
        except Exception:
            cache.abort_append(
                slot_ids,
                expected_start=past_length,
            )
            raise

    def _validate_input_ids(
        self,
        input_ids: torch.Tensor,
        *,
        validate_token_values: bool = True,
    ) -> tuple[int, int]:
        if type(validate_token_values) is not bool:
            raise TypeError("validate_token_values must be a bool")
        if not isinstance(input_ids, torch.Tensor):
            raise TypeError("input_ids must be a torch.Tensor")
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [B,T]")
        if input_ids.dtype != torch.long:
            raise TypeError("input_ids must have dtype torch.long")
        batch_size, sequence_length = input_ids.shape
        if batch_size <= 0 or sequence_length <= 0:
            raise ValueError("batch and sequence dimensions must be positive")
        if sequence_length > self.config.max_position_embeddings:
            raise ValueError("sequence length exceeds model position capacity")
        if input_ids.device != self.token_embedding.weight.device:
            raise ValueError("input_ids and model parameters must share a device")
        if validate_token_values:
            minimum, maximum = torch.aminmax(input_ids)
            if (
                int(minimum.item()) < 0
                or int(maximum.item()) >= self.config.vocab_size
            ):
                raise ValueError("input_ids must satisfy 0 <= token_id < vocab_size")
        return batch_size, sequence_length

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        *,
        attention_backend: str = "eager",
    ) -> torch.Tensor:
        return self.forward_full_prefix(
            input_ids,
            position_ids,
            attention_backend=attention_backend,
        )
