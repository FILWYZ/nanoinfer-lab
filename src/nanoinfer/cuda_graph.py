"""Graph-friendly static Paged-KV Decode and CUDA Graph dispatch."""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .cache import CacheSnapshot
from .executor import CachedForwardOutput, ReferenceExecutor
from .model import NanoInferModel
from .ops import add_rmsnorm
from .paged_cache import PagedKVCacheStorage


@dataclass(frozen=True)
class GraphBucket:
    batch_size: int
    context_length: int


@dataclass(frozen=True)
class CUDAGraphMetrics:
    captures: int
    replays: int
    eager_static_calls: int
    fallback_calls: int
    capture_failures: int
    capture_time_s: float
    captured_memory_bytes: int
    logits_replays: int
    greedy_replays: int


class StaticPagedDecodeCore(nn.Module):
    """Decode one token with only fixed-shape tensor operations.

    ``position_ids`` contains the append position (the previous cache length).
    Rows disabled by ``active_mask`` still execute model math, but their KV
    scatter delta is zero.  This makes padding rows collision-safe without
    reserving a physical scratch block from request capacity.
    """

    def __init__(
        self,
        model: NanoInferModel,
        cache: PagedKVCacheStorage,
        bucket: GraphBucket,
        *,
        output_mode: str = "logits",
    ) -> None:
        super().__init__()
        if bucket.context_length % cache.block_size != 0:
            raise ValueError("context bucket must be divisible by KV block size")
        if bucket.context_length > cache.max_sequence_length:
            raise ValueError("context bucket exceeds runtime sequence capacity")
        if output_mode not in {"logits", "argmax"}:
            raise ValueError("output_mode must be logits or argmax")
        self.model = model
        self.cache = cache
        self.bucket = bucket
        self.output_mode = output_mode
        self.block_count = bucket.context_length // cache.block_size
        self.register_buffer(
            "key_positions",
            torch.arange(bucket.context_length, device=cache.device),
            persistent=False,
        )
        self.register_buffer(
            "head_offsets",
            torch.arange(cache.num_kv_heads, device=cache.device)
            * cache.block_size
            * cache.head_dim,
            persistent=False,
        )
        self.register_buffer(
            "dimension_offsets",
            torch.arange(cache.head_dim, device=cache.device),
            persistent=False,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        active_mask: torch.Tensor,
        block_tables: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.model.token_embedding(input_ids)
        pending_residual: torch.Tensor | None = None
        for layer_index, layer in enumerate(self.model.layers):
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
            attention_output = self._attention(
                layer_index,
                attention_inputs,
                position_ids,
                active_mask,
                block_tables,
            )
            hidden, mlp_inputs = add_rmsnorm(
                layer_inputs,
                attention_output,
                layer.mlp_norm.weight,
                layer.mlp_norm.eps,
            )
            pending_residual = layer.mlp(mlp_inputs)
        if pending_residual is None:
            raise RuntimeError("model must contain at least one Transformer layer")
        _, final_inputs = add_rmsnorm(
            hidden,
            pending_residual,
            self.model.final_norm.weight,
            self.model.final_norm.eps,
        )
        logits = self.model.lm_head(final_inputs)[:, 0, :]
        return logits.argmax(dim=-1) if self.output_mode == "argmax" else logits

    def _attention(
        self,
        layer_index: int,
        inputs: torch.Tensor,
        position_ids: torch.Tensor,
        active_mask: torch.Tensor,
        block_tables: torch.Tensor,
    ) -> torch.Tensor:
        attention = self.model.layers[layer_index].attention
        queries, keys, values = attention.qkv_proj(inputs).split(
            (
                attention.query_projection_size,
                attention.key_value_projection_size,
                attention.key_value_projection_size,
            ),
            dim=-1,
        )
        queries = attention._split_heads(queries, attention.num_heads)
        keys = attention._split_heads(keys, attention.num_kv_heads)
        values = attention._split_heads(values, attention.num_kv_heads)
        if attention.query_norm is not None:
            queries = attention.query_norm(queries)
        if attention.key_norm is not None:
            keys = attention.key_norm(keys)
        queries, keys = self._apply_decode_rope(
            queries,
            keys,
            attention.cos_cache,
            attention.sin_cache,
            position_ids,
            attention.rope_style,
        )
        self._scatter_layer(
            layer_index,
            position_ids,
            active_mask,
            block_tables,
            keys[:, :, 0, :],
            values[:, :, 0, :],
        )
        all_keys = self._gather_layer(self.cache.pool.keys[layer_index], block_tables)
        all_values = self._gather_layer(
            self.cache.pool.values[layer_index], block_tables
        )
        visible = self.key_positions[None, :] <= position_ids[:, None]
        context = F.scaled_dot_product_attention(
            queries,
            attention._expand_kv_heads(all_keys),
            attention._expand_kv_heads(all_values),
            attn_mask=visible[:, None, None, :],
            dropout_p=0.0,
            is_causal=False,
        )
        return attention.output_proj(attention._merge_heads(context))

    def _scatter_layer(
        self,
        layer_index: int,
        position_ids: torch.Tensor,
        active_mask: torch.Tensor,
        block_tables: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> None:
        logical_blocks = torch.div(
            position_ids,
            self.cache.block_size,
            rounding_mode="floor",
        )
        physical_blocks = block_tables.gather(1, logical_blocks[:, None]).squeeze(1)
        offsets = torch.remainder(position_ids, self.cache.block_size)
        block_stride = (
            self.cache.num_kv_heads * self.cache.block_size * self.cache.head_dim
        )
        indices = (
            physical_blocks[:, None, None] * block_stride
            + self.head_offsets[None, :, None]
            + offsets[:, None, None] * self.cache.head_dim
            + self.dimension_offsets[None, None, :]
        )
        for pool, updates in (
            (self.cache.pool.keys[layer_index], keys),
            (self.cache.pool.values[layer_index], values),
        ):
            flat_pool = pool.view(-1)
            flat_indices = indices.reshape(-1)
            old = flat_pool.gather(0, flat_indices).view_as(updates)
            delta = torch.where(
                active_mask[:, None, None],
                updates - old,
                torch.zeros_like(updates),
            )
            flat_pool.scatter_add_(0, flat_indices, delta.reshape(-1))

    def _gather_layer(
        self,
        pool: torch.Tensor,
        block_tables: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = self.bucket.batch_size
        selected = pool.index_select(0, block_tables.reshape(-1))
        selected = selected.view(
            batch_size,
            self.block_count,
            self.cache.num_kv_heads,
            self.cache.block_size,
            self.cache.head_dim,
        )
        return selected.permute(0, 2, 1, 3, 4).reshape(
            batch_size,
            self.cache.num_kv_heads,
            self.bucket.context_length,
            self.cache.head_dim,
        )

    @staticmethod
    def _apply_decode_rope(
        queries: torch.Tensor,
        keys: torch.Tensor,
        cos_cache: torch.Tensor,
        sin_cache: torch.Tensor,
        position_ids: torch.Tensor,
        style: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        half_dim = queries.shape[-1] // 2
        selected_cos = cos_cache.index_select(0, position_ids).view(
            position_ids.shape[0], 1, 1, half_dim
        )
        selected_sin = sin_cache.index_select(0, position_ids).view(
            position_ids.shape[0], 1, 1, half_dim
        )
        compute_dtype = (
            torch.float32
            if queries.dtype in (torch.float16, torch.bfloat16)
            else queries.dtype
        )
        selected_cos = selected_cos.to(dtype=compute_dtype)
        selected_sin = selected_sin.to(dtype=compute_dtype)

        def rotate(values: torch.Tensor) -> torch.Tensor:
            source = values.to(dtype=compute_dtype)
            if style == "interleaved":
                first = source[..., 0::2]
                second = source[..., 1::2]
                return torch.stack(
                    (
                        first * selected_cos - second * selected_sin,
                        first * selected_sin + second * selected_cos,
                    ),
                    dim=-1,
                ).flatten(-2).to(dtype=values.dtype)
            first, second = source.chunk(2, dim=-1)
            repeated_cos = torch.cat((selected_cos, selected_cos), dim=-1)
            repeated_sin = torch.cat((selected_sin, selected_sin), dim=-1)
            rotated_half = torch.cat((-second, first), dim=-1)
            return (source * repeated_cos + rotated_half * repeated_sin).to(
                dtype=values.dtype
            )

        return rotate(queries), rotate(keys)


class _CapturedBucket:
    def __init__(self, core: StaticPagedDecodeCore) -> None:
        # CUDA Graph records raw addresses for module buffers as well as inputs.
        # Keep the core alive for the entire captured graph lifetime so allocator
        # reuse cannot silently turn an index buffer into unrelated storage.
        self.core = core
        bucket = core.bucket
        device = core.cache.device
        self.input_ids = torch.zeros((bucket.batch_size, 1), device=device, dtype=torch.long)
        self.position_ids = torch.zeros(bucket.batch_size, device=device, dtype=torch.long)
        self.active_mask = torch.zeros(bucket.batch_size, device=device, dtype=torch.bool)
        self.block_tables = torch.zeros(
            (bucket.batch_size, core.block_count), device=device, dtype=torch.long
        )
        warmup_stream = torch.cuda.Stream(device=device)
        warmup_stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(warmup_stream), torch.inference_mode():
            for _ in range(2):
                core(
                    self.input_ids,
                    self.position_ids,
                    self.active_mask,
                    self.block_tables,
                )
        torch.cuda.current_stream(device).wait_stream(warmup_stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph), torch.inference_mode():
            self.output = core(
                self.input_ids,
                self.position_ids,
                self.active_mask,
                self.block_tables,
            )

    def replay(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        active_mask: torch.Tensor,
        block_tables: torch.Tensor,
    ) -> torch.Tensor:
        self.input_ids.copy_(input_ids)
        self.position_ids.copy_(position_ids)
        self.active_mask.copy_(active_mask)
        self.block_tables.copy_(block_tables)
        self.graph.replay()
        return self.output


class CUDAGraphDecodeDispatcher:
    """Map dynamic Decode groups to static batch/context buckets."""

    def __init__(
        self,
        executor: ReferenceExecutor,
        *,
        batch_buckets: tuple[int, ...] = (1, 2, 4, 8, 16),
        context_buckets: tuple[int, ...] = (16, 32, 64, 128, 256, 512),
        mode: str = "auto",
    ) -> None:
        if not isinstance(executor.cache, PagedKVCacheStorage):
            raise TypeError("CUDA Graph Decode requires the paged KV backend")
        if mode not in {"auto", "cuda_graph", "eager_static"}:
            raise ValueError("mode must be auto, cuda_graph, or eager_static")
        self.executor = executor
        self.cache = executor.cache
        self.batch_buckets = self._normalize_buckets(
            batch_buckets, executor.runtime.max_batch_size, "batch"
        )
        raw_context = self._normalize_buckets(
            context_buckets, executor.runtime.max_sequence_length, "context"
        )
        if any(value % self.cache.block_size for value in raw_context):
            raise ValueError("context buckets must be divisible by KV block size")
        self.context_buckets = raw_context
        self.mode = mode
        self._captured: dict[tuple[GraphBucket, str], _CapturedBucket] = {}
        self._disabled_buckets: set[tuple[GraphBucket, str]] = set()
        self._captures = 0
        self._replays = 0
        self._eager_static_calls = 0
        self._fallback_calls = 0
        self._capture_failures = 0
        self._capture_time_s = 0.0
        self._captured_memory_bytes = 0
        self._logits_replays = 0
        self._greedy_replays = 0

    def decode(
        self,
        next_token_ids: torch.Tensor,
        slot_ids: tuple[int, ...],
        *,
        trusted_token_ids: bool = False,
    ) -> CachedForwardOutput:
        values, snapshot, is_fallback = self._decode_static(
            next_token_ids,
            slot_ids,
            trusted_token_ids=trusted_token_ids,
            output_mode="logits",
        )
        if is_fallback:
            return values
        logits = values
        return CachedForwardOutput(
            logits=logits[:, None, :],
            last_logits=logits,
            cache=snapshot,
        )

    def decode_token_ids(
        self,
        next_token_ids: torch.Tensor,
        slot_ids: tuple[int, ...],
        *,
        trusted_token_ids: bool = False,
    ) -> torch.Tensor:
        """Run Greedy argmax inside the static/CUDA Graph Decode path."""

        values, _, is_fallback = self._decode_static(
            next_token_ids,
            slot_ids,
            trusted_token_ids=trusted_token_ids,
            output_mode="argmax",
        )
        if is_fallback:
            return values.last_logits.argmax(dim=-1)
        return values

    def _decode_static(
        self,
        next_token_ids: torch.Tensor,
        slot_ids: tuple[int, ...],
        *,
        trusted_token_ids: bool,
        output_mode: str,
    ) -> tuple[
        torch.Tensor | CachedForwardOutput,
        CacheSnapshot | None,
        bool,
    ]:
        self.executor.validate_runtime_input(next_token_ids)
        if next_token_ids.shape[1] != 1 or len(slot_ids) != next_token_ids.shape[0]:
            raise ValueError("decode requires one [B,1] token row per cache slot")
        if not trusted_token_ids:
            minimum = int(next_token_ids.min().item())
            maximum = int(next_token_ids.max().item())
            if minimum < 0 or maximum >= self.executor.model.config.vocab_size:
                raise ValueError("input token id is outside the model vocabulary")
        past_lengths = self.cache.snapshot(slot_ids).lengths
        max_past_length = max(past_lengths)
        bucket = self._select_bucket(len(slot_ids), max_past_length + 1)
        if bucket is None:
            if len(set(past_lengths)) != 1:
                raise RuntimeError(
                    "ragged decode has no static context bucket large enough"
                )
            self._fallback_calls += 1
            return self.executor.decode(
                next_token_ids, slot_ids, trusted_token_ids=True
            ), None, True
        self.cache.prepare_external_append_ragged(
            slot_ids,
            expected_starts=past_lengths,
        )
        try:
            block_tables = self._padded_block_tables(slot_ids, bucket)
            positions = torch.zeros(
                bucket.batch_size, device=self.cache.device, dtype=torch.long
            )
            positions[: len(slot_ids)] = torch.tensor(
                past_lengths,
                device=self.cache.device,
                dtype=torch.long,
            )
            active = torch.zeros(
                bucket.batch_size, device=self.cache.device, dtype=torch.bool
            )
            active[: len(slot_ids)] = True
            inputs = torch.zeros(
                (bucket.batch_size, 1), device=self.cache.device, dtype=torch.long
            )
            inputs[: len(slot_ids)].copy_(next_token_ids)
            values = self._run_bucket(
                bucket,
                inputs,
                positions,
                active,
                block_tables,
                output_mode=output_mode,
            )
            snapshot = self.cache.commit_external_append_ragged(
                slot_ids,
                expected_starts=past_lengths,
            )
        except Exception:
            self.cache.abort_external_append_ragged(
                slot_ids,
                expected_starts=past_lengths,
            )
            raise
        return values[: len(slot_ids)].clone(), snapshot, False

    def metrics(self) -> CUDAGraphMetrics:
        return CUDAGraphMetrics(
            captures=self._captures,
            replays=self._replays,
            eager_static_calls=self._eager_static_calls,
            fallback_calls=self._fallback_calls,
            capture_failures=self._capture_failures,
            capture_time_s=self._capture_time_s,
            captured_memory_bytes=self._captured_memory_bytes,
            logits_replays=self._logits_replays,
            greedy_replays=self._greedy_replays,
        )

    def _run_bucket(
        self,
        bucket: GraphBucket,
        inputs: torch.Tensor,
        positions: torch.Tensor,
        active: torch.Tensor,
        block_tables: torch.Tensor,
        *,
        output_mode: str = "logits",
    ) -> torch.Tensor:
        capture_key = (bucket, output_mode)
        use_graph = self.mode != "eager_static" and self.cache.device.type == "cuda"
        if use_graph and capture_key not in self._disabled_buckets:
            captured = self._captured.get(capture_key)
            if captured is None:
                started_at = time.perf_counter()
                memory_before = (
                    torch.cuda.memory_allocated(self.cache.device)
                    if self.cache.device.type == "cuda"
                    else 0
                )
                try:
                    core = StaticPagedDecodeCore(
                        self.executor.model,
                        self.cache,
                        bucket,
                        output_mode=output_mode,
                    )
                    captured = _CapturedBucket(core)
                except Exception:
                    self._capture_failures += 1
                    self._disabled_buckets.add(capture_key)
                    if self.mode == "cuda_graph":
                        raise
                else:
                    self._captured[capture_key] = captured
                    self._captures += 1
                    self._capture_time_s += time.perf_counter() - started_at
                    self._captured_memory_bytes += max(
                        0,
                        torch.cuda.memory_allocated(self.cache.device) - memory_before,
                    )
            if captured is not None:
                self._replays += 1
                if output_mode == "argmax":
                    self._greedy_replays += 1
                else:
                    self._logits_replays += 1
                return captured.replay(inputs, positions, active, block_tables)
        self._eager_static_calls += 1
        core = StaticPagedDecodeCore(
            self.executor.model,
            self.cache,
            bucket,
            output_mode=output_mode,
        )
        with torch.inference_mode():
            return core(inputs, positions, active, block_tables)

    def _padded_block_tables(
        self,
        slot_ids: tuple[int, ...],
        bucket: GraphBucket,
    ) -> torch.Tensor:
        active = self.cache.external_block_table_tensor(
            slot_ids,
            block_count=bucket.context_length // self.cache.block_size,
        )
        result = torch.zeros(
            (bucket.batch_size, active.shape[1]),
            device=self.cache.device,
            dtype=torch.long,
        )
        result[: len(slot_ids)].copy_(active)
        return result

    def _select_bucket(
        self, batch_size: int, context_length: int
    ) -> GraphBucket | None:
        batch = next((value for value in self.batch_buckets if value >= batch_size), None)
        context = next(
            (value for value in self.context_buckets if value >= context_length), None
        )
        if batch is None or context is None:
            return None
        return GraphBucket(batch, context)

    def context_bucket_for(self, context_length: int) -> int | None:
        """Return the static context bucket used to coalesce ragged requests."""

        if type(context_length) is not int or context_length <= 0:
            raise ValueError("context_length must be a positive int")
        return next(
            (value for value in self.context_buckets if value >= context_length), None
        )

    @staticmethod
    def _normalize_buckets(
        values: tuple[int, ...], maximum: int, label: str
    ) -> tuple[int, ...]:
        if not values or any(type(value) is not int or value <= 0 for value in values):
            raise ValueError(f"{label} buckets must contain positive ints")
        normalized = tuple(sorted(set(values)))
        if normalized[-1] > maximum:
            raise ValueError(f"{label} bucket exceeds runtime capacity")
        return normalized
