"""Block-managed Paged KV cache baseline with transactional appends."""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field

import torch

from .cache import CacheSnapshot, KVCacheBackend, KVCacheMetrics
from .config import ModelConfig, RuntimeConfig
from .rope import apply_rope


class KVBlockPool:
    """Physical K/V storage shared by all requests."""

    def __init__(
        self,
        model_config: ModelConfig,
        runtime_config: RuntimeConfig,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.num_layers = model_config.num_hidden_layers
        self.num_blocks = (
            runtime_config.cache_capacity_tokens // runtime_config.kv_block_size
        )
        self.num_kv_heads = model_config.num_key_value_heads
        self.block_size = runtime_config.kv_block_size
        self.head_dim = model_config.head_dim
        shape = (
            self.num_layers,
            self.num_blocks,
            self.num_kv_heads,
            self.block_size,
            self.head_dim,
        )
        # Static graph writes use an additive delta so padded rows can safely
        # collide with a real physical block.  Zero initialization guarantees
        # that an as-yet unwritten token never contributes NaN/Inf to that delta.
        self.keys = torch.zeros(shape, device=device, dtype=dtype)
        self.values = torch.zeros(shape, device=device, dtype=dtype)

    @property
    def device(self) -> torch.device:
        return self.keys.device

    @property
    def dtype(self) -> torch.dtype:
        return self.keys.dtype

    @property
    def physical_bytes(self) -> int:
        return (
            self.keys.numel() * self.keys.element_size()
            + self.values.numel() * self.values.element_size()
        )


class BlockAllocator:
    """Deterministic allocator with all-or-nothing allocation semantics."""

    def __init__(self, num_blocks: int) -> None:
        if type(num_blocks) is not int or num_blocks <= 0:
            raise ValueError("num_blocks must be a positive int")
        self.num_blocks = num_blocks
        self._free = list(range(num_blocks))
        self._allocated: set[int] = set()
        self._refcounts: dict[int, int] = {}

    @property
    def free_blocks(self) -> int:
        return len(self._free)

    @property
    def allocated_blocks(self) -> int:
        return len(self._allocated)

    def allocate(self, count: int) -> tuple[int, ...]:
        if type(count) is not int or count < 0:
            raise ValueError("allocation count must be a non-negative int")
        if count > self.free_blocks:
            raise RuntimeError(
                "paged KV cache is out of blocks: "
                f"requested={count}, free={self.free_blocks}"
            )
        selected = tuple(self._free[:count])
        del self._free[:count]
        self._allocated.update(selected)
        self._refcounts.update({block_id: 1 for block_id in selected})
        return selected

    def retain(self, block_ids: Sequence[int]) -> None:
        normalized = tuple(block_ids)
        if len(set(normalized)) != len(normalized):
            raise ValueError("block_ids must be unique")
        for block_id in normalized:
            if block_id not in self._allocated:
                raise RuntimeError(f"block {block_id} is not allocated")
        for block_id in normalized:
            self._refcounts[block_id] += 1

    def refcount(self, block_id: int) -> int:
        if block_id not in self._allocated:
            raise RuntimeError(f"block {block_id} is not allocated")
        return self._refcounts[block_id]

    def free(self, block_ids: Sequence[int]) -> None:
        normalized = tuple(block_ids)
        if len(set(normalized)) != len(normalized):
            raise ValueError("block_ids must be unique")
        for block_id in normalized:
            if type(block_id) is not int or not 0 <= block_id < self.num_blocks:
                raise IndexError(f"block id out of range: {block_id}")
            if block_id not in self._allocated:
                raise RuntimeError(f"block {block_id} is not allocated")
        released: list[int] = []
        for block_id in normalized:
            self._refcounts[block_id] -= 1
            if self._refcounts[block_id] == 0:
                del self._refcounts[block_id]
                self._allocated.remove(block_id)
                released.append(block_id)
        self._free.extend(released)
        self._free.sort()


@dataclass
class BlockTable:
    """Map request-local logical token blocks to physical pool blocks."""

    max_blocks: int
    block_ids: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        if type(self.max_blocks) is not int or self.max_blocks <= 0:
            raise ValueError("max_blocks must be a positive int")

    def blocks_required(self, token_count: int, block_size: int) -> int:
        if type(token_count) is not int or token_count < 0:
            raise ValueError("token_count must be a non-negative int")
        required = math.ceil(token_count / block_size)
        if required > self.max_blocks:
            raise RuntimeError("request exceeds its maximum KV block table length")
        return required

    def additional_blocks(self, token_count: int, block_size: int) -> int:
        return self.blocks_required(token_count, block_size) - len(self.block_ids)

    def extend(self, block_ids: Sequence[int]) -> None:
        additions = tuple(block_ids)
        if len(self.block_ids) + len(additions) > self.max_blocks:
            raise RuntimeError("block table capacity exceeded")
        self.block_ids.extend(additions)

    def truncate(self, block_count: int) -> tuple[int, ...]:
        if type(block_count) is not int or not 0 <= block_count <= len(self.block_ids):
            raise ValueError("invalid block table truncation")
        removed = tuple(self.block_ids[block_count:])
        del self.block_ids[block_count:]
        return removed

    def physical_location(
        self, token_position: int, block_size: int
    ) -> tuple[int, int]:
        if type(token_position) is not int or token_position < 0:
            raise ValueError("token_position must be a non-negative int")
        logical_block, offset = divmod(token_position, block_size)
        if logical_block >= len(self.block_ids):
            raise RuntimeError("logical token has no allocated KV block")
        return self.block_ids[logical_block], offset


@dataclass
class _PendingAppend:
    expected_start: int
    append_length: int
    original_block_count: int
    new_block_ids: tuple[int, ...]
    staged_layers: set[int] = field(default_factory=set)


@dataclass
class RequestKVState:
    request_id: int
    block_table: BlockTable
    length: int = 0
    pending: _PendingAppend | None = None


class PagedKVCacheStorage(KVCacheBackend):
    """Paged cache with request-scoped block tables and atomic publication."""

    def __init__(
        self,
        model_config: ModelConfig,
        runtime_config: RuntimeConfig,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        if runtime_config.cache_backend != "paged":
            raise ValueError("PagedKVCacheStorage requires cache_backend='paged'")
        self.num_layers = model_config.num_hidden_layers
        self.num_slots = runtime_config.max_batch_size
        self.num_kv_heads = model_config.num_key_value_heads
        self.max_sequence_length = runtime_config.max_sequence_length
        self.head_dim = model_config.head_dim
        self.block_size = runtime_config.kv_block_size
        self.pool = KVBlockPool(
            model_config,
            runtime_config,
            device=device,
            dtype=dtype,
        )
        self.allocator = BlockAllocator(self.pool.num_blocks)
        self._states: dict[int, RequestKVState] = {}
        self._free_request_ids = list(range(self.num_slots))
        self._request_indices = torch.arange(
            self.num_slots,
            device=device,
            dtype=torch.long,
        )
        self._position_indices = torch.arange(
            self.max_sequence_length,
            device=device,
            dtype=torch.long,
        )
        self._max_blocks_per_request = math.ceil(
            self.max_sequence_length / self.block_size
        )

    @property
    def device(self) -> torch.device:
        return self.pool.device

    @property
    def dtype(self) -> torch.dtype:
        return self.pool.dtype

    def lease(self, count: int) -> tuple[int, ...]:
        if type(count) is not int or count <= 0:
            raise ValueError("lease count must be a positive int")
        if count > len(self._free_request_ids):
            raise RuntimeError(
                "insufficient free cache request states: "
                f"requested={count}, available={len(self._free_request_ids)}"
            )
        selected = tuple(self._free_request_ids[:count])
        del self._free_request_ids[:count]
        for request_id in selected:
            self._states[request_id] = RequestKVState(
                request_id=request_id,
                block_table=BlockTable(self._max_blocks_per_request),
            )
        return selected

    def release(self, slot_ids: Sequence[int]) -> None:
        normalized = self._validate_slot_ids(slot_ids)
        for request_id in normalized:
            state = self._states[request_id]
            if state.pending is not None:
                self._abort_state(state)
            blocks = state.block_table.truncate(0)
            if blocks:
                self.allocator.free(blocks)
            del self._states[request_id]
        self._free_request_ids.extend(normalized)
        self._free_request_ids.sort()

    def snapshot(self, slot_ids: Sequence[int]) -> CacheSnapshot:
        normalized = self._validate_slot_ids(slot_ids)
        return CacheSnapshot(
            slot_ids=normalized,
            lengths=tuple(self._states[request_id].length for request_id in normalized),
        )

    def common_length(self, slot_ids: Sequence[int]) -> int:
        snapshot = self.snapshot(slot_ids)
        if len(set(snapshot.lengths)) != 1:
            raise ValueError(
                "the current batched path requires equal cache lengths, "
                f"got {snapshot.lengths}"
            )
        return snapshot.lengths[0]

    def slot_index_tensor(self, slot_ids: Sequence[int]) -> torch.Tensor:
        normalized = self._validate_slot_ids(slot_ids)
        first = normalized[0]
        if normalized == tuple(range(first, first + len(normalized))):
            return self._request_indices.narrow(0, first, len(normalized))
        return torch.tensor(normalized, device=self.device, dtype=torch.long)

    def position_tensor(
        self, *, start: int, length: int, batch_size: int
    ) -> torch.Tensor:
        for name, value in (
            ("start", start),
            ("length", length),
            ("batch_size", batch_size),
        ):
            if type(value) is not int:
                raise TypeError(f"{name} must be an int")
        if start < 0 or length <= 0 or batch_size <= 0:
            raise ValueError("position range and batch_size must be positive")
        if start + length > self.max_sequence_length:
            raise ValueError("position range exceeds cache capacity")
        return self._position_indices.narrow(0, start, length).expand(batch_size, -1)

    def read_layer(
        self,
        layer_index: int,
        slot_ids: Sequence[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        normalized = self._validate_slot_ids(slot_ids)
        return self._gather_layer(
            layer_index, normalized, self.common_length(normalized)
        )

    def read_staged_layer(
        self,
        layer_index: int,
        slot_ids: Sequence[int],
        *,
        expected_start: int,
        append_length: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        normalized = self._validate_slot_ids(slot_ids)
        self._validate_pending(normalized, expected_start, append_length)
        return self._gather_layer(
            layer_index,
            normalized,
            expected_start + append_length,
        )

    def stage_rotated_layer(
        self,
        layer_index: int,
        slot_ids: Sequence[int],
        *,
        expected_start: int,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        cos_cache: torch.Tensor,
        sin_cache: torch.Tensor,
        position_ids: torch.Tensor,
        slot_indices: torch.Tensor,
        rope_style: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del slot_indices
        rotated_queries, rotated_keys = apply_rope(
            queries,
            keys,
            cos_cache,
            sin_cache,
            position_ids,
            style=rope_style,
        )
        all_keys, all_values = self.stage_layer(
            layer_index,
            slot_ids,
            expected_start=expected_start,
            keys=rotated_keys,
            values=values,
        )
        return rotated_queries, all_keys, all_values

    def stage_layer(
        self,
        layer_index: int,
        slot_ids: Sequence[int],
        *,
        expected_start: int,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._validate_layer_index(layer_index)
        normalized = self._validate_slot_ids(slot_ids)
        append_length = self._validate_append_pair(normalized, keys, values)
        self._ensure_pending(normalized, expected_start, append_length)
        end = expected_start + append_length
        with torch.no_grad():
            for batch_index, request_id in enumerate(normalized):
                table = self._states[request_id].block_table
                source_start = 0
                token_position = expected_start
                while token_position < end:
                    block_id, block_offset = table.physical_location(
                        token_position,
                        self.block_size,
                    )
                    copy_length = min(
                        end - token_position,
                        self.block_size - block_offset,
                    )
                    source_end = source_start + copy_length
                    self.pool.keys[
                        layer_index,
                        block_id,
                        :,
                        block_offset : block_offset + copy_length,
                        :,
                    ].copy_(keys[batch_index, :, source_start:source_end, :])
                    self.pool.values[
                        layer_index,
                        block_id,
                        :,
                        block_offset : block_offset + copy_length,
                        :,
                    ].copy_(values[batch_index, :, source_start:source_end, :])
                    source_start = source_end
                    token_position += copy_length
                pending = self._states[request_id].pending
                if pending is None:
                    raise RuntimeError("missing pending append after allocation")
                pending.staged_layers.add(layer_index)
        return self._gather_layer(layer_index, normalized, end)

    def commit_append(
        self,
        slot_ids: Sequence[int],
        *,
        expected_start: int,
        append_length: int,
    ) -> CacheSnapshot:
        normalized = self._validate_slot_ids(slot_ids)
        self._validate_pending(normalized, expected_start, append_length)
        required_layers = set(range(self.num_layers))
        for request_id in normalized:
            pending = self._states[request_id].pending
            if pending is None or pending.staged_layers != required_layers:
                raise RuntimeError("cannot commit before every KV layer is staged")
        end = expected_start + append_length
        for request_id in normalized:
            state = self._states[request_id]
            state.length = end
            state.pending = None
        return self.snapshot(normalized)

    def abort_append(
        self,
        slot_ids: Sequence[int],
        *,
        expected_start: int,
    ) -> None:
        normalized = self._validate_slot_ids(slot_ids)
        for request_id in normalized:
            state = self._states[request_id]
            if state.length != expected_start:
                raise RuntimeError("cache length changed before append abort")
        for request_id in normalized:
            state = self._states[request_id]
            if state.pending is not None:
                self._abort_state(state)

    def append_all_layers(
        self,
        slot_ids: Sequence[int],
        *,
        expected_start: int,
        layer_keys: Sequence[torch.Tensor],
        layer_values: Sequence[torch.Tensor],
    ) -> CacheSnapshot:
        if len(layer_keys) != self.num_layers or len(layer_values) != self.num_layers:
            raise ValueError("one K/V tensor is required for every model layer")
        append_length: int | None = None
        try:
            for layer_index, (keys, values) in enumerate(zip(layer_keys, layer_values)):
                current = int(keys.shape[2]) if keys.ndim == 4 else -1
                if append_length is None:
                    append_length = current
                elif append_length != current:
                    raise ValueError("all layers must append the same token count")
                self.stage_layer(
                    layer_index,
                    slot_ids,
                    expected_start=expected_start,
                    keys=keys,
                    values=values,
                )
            if append_length is None:
                raise ValueError("no layer tensors were provided")
            return self.commit_append(
                slot_ids,
                expected_start=expected_start,
                append_length=append_length,
            )
        except Exception:
            self.abort_append(slot_ids, expected_start=expected_start)
            raise

    def metrics(self) -> KVCacheMetrics:
        total = self.pool.num_blocks * self.block_size
        allocated = self.allocator.allocated_blocks * self.block_size
        used = sum(state.length for state in self._states.values())
        return KVCacheMetrics(
            backend="paged",
            total_capacity_tokens=total,
            allocated_capacity_tokens=allocated,
            used_tokens=used,
            free_capacity_tokens=self.allocator.free_blocks * self.block_size,
            total_blocks=self.pool.num_blocks,
            allocated_blocks=self.allocator.allocated_blocks,
            free_blocks=self.allocator.free_blocks,
            utilization=used / total if total else 0.0,
            reservation_efficiency=used / allocated if allocated else 0.0,
            physical_bytes=self.pool.physical_bytes,
        )

    def request_state(self, request_id: int) -> RequestKVState:
        """Expose read-only-by-convention state for scheduling and diagnostics."""

        return self._states[self._validate_slot_ids((request_id,))[0]]

    def prepare_external_append(
        self,
        slot_ids: Sequence[int],
        *,
        expected_start: int,
        append_length: int = 1,
    ) -> None:
        """Reserve blocks for an append whose tensor writes happen externally.

        CUDA Graph replay cannot execute the Python allocator.  The dispatcher
        therefore reserves any boundary block before replay and only publishes
        the new logical length after every layer has been written successfully.
        """

        normalized = self._validate_slot_ids(slot_ids)
        self.prepare_external_append_ragged(
            normalized,
            expected_starts=(expected_start,) * len(normalized),
            append_length=append_length,
        )

    def prepare_external_append_ragged(
        self,
        slot_ids: Sequence[int],
        *,
        expected_starts: Sequence[int],
        append_length: int = 1,
    ) -> None:
        """Atomically reserve an external append for heterogeneous KV lengths."""

        normalized = self._validate_slot_ids(slot_ids)
        starts = self._validate_expected_starts(normalized, expected_starts)
        self._ensure_pending_ragged(normalized, starts, append_length)

    def external_block_table_tensor(
        self,
        slot_ids: Sequence[int],
        *,
        block_count: int,
        fill_block_id: int = 0,
    ) -> torch.Tensor:
        """Materialize fixed-width physical block tables for static execution."""

        normalized = self._validate_slot_ids(slot_ids)
        if type(block_count) is not int or not 0 < block_count <= self._max_blocks_per_request:
            raise ValueError("block_count is outside the request block-table capacity")
        if (
            type(fill_block_id) is not int
            or not 0 <= fill_block_id < self.pool.num_blocks
        ):
            raise ValueError("fill_block_id is outside the physical KV pool")
        rows: list[list[int]] = []
        for request_id in normalized:
            blocks = self._states[request_id].block_table.block_ids
            if len(blocks) > block_count:
                raise ValueError("block_count is smaller than an active block table")
            rows.append(blocks + [fill_block_id] * (block_count - len(blocks)))
        return torch.tensor(rows, device=self.device, dtype=torch.long)

    def commit_external_append(
        self,
        slot_ids: Sequence[int],
        *,
        expected_start: int,
        append_length: int = 1,
    ) -> CacheSnapshot:
        """Publish an external append after the graph wrote every KV layer."""

        normalized = self._validate_slot_ids(slot_ids)
        return self.commit_external_append_ragged(
            normalized,
            expected_starts=(expected_start,) * len(normalized),
            append_length=append_length,
        )

    def commit_external_append_ragged(
        self,
        slot_ids: Sequence[int],
        *,
        expected_starts: Sequence[int],
        append_length: int = 1,
    ) -> CacheSnapshot:
        """Publish heterogeneous graph writes as one logical transaction."""

        normalized = self._validate_slot_ids(slot_ids)
        starts = self._validate_expected_starts(normalized, expected_starts)
        self._validate_pending_ragged(normalized, starts, append_length)
        required_layers = set(range(self.num_layers))
        for request_id in normalized:
            pending = self._states[request_id].pending
            if pending is None:
                raise RuntimeError("request has no pending external KV append")
            pending.staged_layers.update(required_layers)
        for request_id, expected_start in zip(normalized, starts):
            state = self._states[request_id]
            state.length = expected_start + append_length
            state.pending = None
        return self.snapshot(normalized)

    def abort_external_append_ragged(
        self,
        slot_ids: Sequence[int],
        *,
        expected_starts: Sequence[int],
    ) -> None:
        """Rollback all allocations belonging to a heterogeneous append."""

        normalized = self._validate_slot_ids(slot_ids)
        starts = self._validate_expected_starts(normalized, expected_starts)
        for request_id, expected_start in zip(normalized, starts):
            state = self._states[request_id]
            if state.length != expected_start:
                raise RuntimeError("cache length changed before append abort")
        for request_id in normalized:
            self._abort_state(self._states[request_id])

    def _ensure_pending_ragged(
        self,
        normalized: tuple[int, ...],
        expected_starts: tuple[int, ...],
        append_length: int,
    ) -> None:
        self._validate_ragged_ends(normalized, expected_starts, append_length)
        existing = [self._states[request_id].pending for request_id in normalized]
        if any(pending is not None for pending in existing):
            self._validate_pending_ragged(
                normalized, expected_starts, append_length
            )
            return

        ends = [start + append_length for start in expected_starts]
        additions = [
            self._states[request_id].block_table.additional_blocks(end, self.block_size)
            for request_id, end in zip(normalized, ends)
        ]
        allocated = self.allocator.allocate(sum(additions))
        cursor = 0
        try:
            for request_id, expected_start, count in zip(
                normalized, expected_starts, additions
            ):
                state = self._states[request_id]
                original_count = len(state.block_table.block_ids)
                new_blocks = allocated[cursor : cursor + count]
                cursor += count
                state.block_table.extend(new_blocks)
                state.pending = _PendingAppend(
                    expected_start=expected_start,
                    append_length=append_length,
                    original_block_count=original_count,
                    new_block_ids=tuple(new_blocks),
                )
        except Exception:
            for request_id in normalized:
                state = self._states[request_id]
                if state.pending is not None:
                    state.block_table.truncate(state.pending.original_block_count)
                    state.pending = None
            if allocated:
                self.allocator.free(allocated)
            raise

    def _validate_pending_ragged(
        self,
        normalized: tuple[int, ...],
        expected_starts: tuple[int, ...],
        append_length: int,
    ) -> None:
        self._validate_ragged_ends(normalized, expected_starts, append_length)
        for request_id, expected_start in zip(normalized, expected_starts):
            pending = self._states[request_id].pending
            if pending is None:
                raise RuntimeError("request has no pending KV append")
            if (
                pending.expected_start != expected_start
                or pending.append_length != append_length
            ):
                raise RuntimeError("request has a different pending KV append")

    def _validate_ragged_ends(
        self,
        normalized: tuple[int, ...],
        expected_starts: tuple[int, ...],
        append_length: int,
    ) -> None:
        if type(append_length) is not int or append_length <= 0:
            raise ValueError("append_length must be a positive int")
        for request_id, expected_start in zip(normalized, expected_starts):
            if self._states[request_id].length != expected_start:
                raise RuntimeError("cache length changed before append")
            if expected_start + append_length > self.max_sequence_length:
                raise RuntimeError("KV cache request length capacity exceeded")

    @staticmethod
    def _validate_expected_starts(
        normalized: tuple[int, ...], expected_starts: Sequence[int]
    ) -> tuple[int, ...]:
        starts = tuple(expected_starts)
        if len(starts) != len(normalized):
            raise ValueError("one expected start is required for every cache slot")
        if any(type(start) is not int or start < 0 for start in starts):
            raise ValueError("expected starts must be non-negative ints")
        return starts

    def _ensure_pending(
        self,
        normalized: tuple[int, ...],
        expected_start: int,
        append_length: int,
    ) -> None:
        self._validate_end(normalized, expected_start, append_length)
        existing = [self._states[request_id].pending for request_id in normalized]
        if any(pending is not None for pending in existing):
            self._validate_pending(normalized, expected_start, append_length)
            return

        end = expected_start + append_length
        additions = [
            self._states[request_id].block_table.additional_blocks(end, self.block_size)
            for request_id in normalized
        ]
        allocated = self.allocator.allocate(sum(additions))
        cursor = 0
        try:
            for request_id, count in zip(normalized, additions):
                state = self._states[request_id]
                original_count = len(state.block_table.block_ids)
                new_blocks = allocated[cursor : cursor + count]
                cursor += count
                state.block_table.extend(new_blocks)
                state.pending = _PendingAppend(
                    expected_start=expected_start,
                    append_length=append_length,
                    original_block_count=original_count,
                    new_block_ids=tuple(new_blocks),
                )
        except Exception:
            for request_id in normalized:
                state = self._states[request_id]
                if state.pending is not None:
                    state.block_table.truncate(state.pending.original_block_count)
                    state.pending = None
            if allocated:
                self.allocator.free(allocated)
            raise

    def _validate_pending(
        self,
        normalized: tuple[int, ...],
        expected_start: int,
        append_length: int,
    ) -> None:
        self._validate_end(normalized, expected_start, append_length)
        for request_id in normalized:
            pending = self._states[request_id].pending
            if pending is None:
                raise RuntimeError("request has no pending KV append")
            if (
                pending.expected_start != expected_start
                or pending.append_length != append_length
            ):
                raise RuntimeError("request has a different pending KV append")

    def _validate_end(
        self,
        normalized: tuple[int, ...],
        expected_start: int,
        append_length: int,
    ) -> None:
        if type(expected_start) is not int or expected_start < 0:
            raise ValueError("expected_start must be a non-negative int")
        if type(append_length) is not int or append_length <= 0:
            raise ValueError("append_length must be a positive int")
        if any(
            self._states[request_id].length != expected_start
            for request_id in normalized
        ):
            raise RuntimeError("cache length changed before append")
        if expected_start + append_length > self.max_sequence_length:
            raise RuntimeError("KV cache request length capacity exceeded")

    def _abort_state(self, state: RequestKVState) -> None:
        pending = state.pending
        if pending is None:
            return
        removed = state.block_table.truncate(pending.original_block_count)
        if removed != pending.new_block_ids:
            raise RuntimeError("pending block allocation bookkeeping is inconsistent")
        if removed:
            self.allocator.free(removed)
        state.pending = None

    def _gather_layer(
        self,
        layer_index: int,
        normalized: tuple[int, ...],
        length: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._validate_layer_index(layer_index)
        row_keys: list[torch.Tensor] = []
        row_values: list[torch.Tensor] = []
        for request_id in normalized:
            table = self._states[request_id].block_table
            keys: list[torch.Tensor] = []
            values: list[torch.Tensor] = []
            remaining = length
            for block_id in table.block_ids:
                take = min(remaining, self.block_size)
                if take <= 0:
                    break
                keys.append(self.pool.keys[layer_index, block_id, :, :take, :])
                values.append(self.pool.values[layer_index, block_id, :, :take, :])
                remaining -= take
            if remaining != 0:
                raise RuntimeError("block table does not cover requested KV prefix")
            if length == 0:
                row_keys.append(
                    self.pool.keys.new_empty((self.num_kv_heads, 0, self.head_dim))
                )
                row_values.append(
                    self.pool.values.new_empty((self.num_kv_heads, 0, self.head_dim))
                )
            else:
                row_keys.append(torch.cat(keys, dim=1))
                row_values.append(torch.cat(values, dim=1))
        return torch.stack(row_keys), torch.stack(row_values)

    def _validate_append_pair(
        self,
        normalized: tuple[int, ...],
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> int:
        if not isinstance(keys, torch.Tensor) or not isinstance(values, torch.Tensor):
            raise TypeError("keys and values must be tensors")
        if keys.shape != values.shape or keys.ndim != 4:
            raise ValueError("appended K/V must share shape [B,Hkv,T,D]")
        if keys.device != self.device or values.device != self.device:
            raise ValueError("appended K/V must match cache device")
        if keys.dtype != self.dtype or values.dtype != self.dtype:
            raise ValueError("appended K/V must match cache dtype")
        if tuple(keys.shape[:2]) != (len(normalized), self.num_kv_heads):
            raise ValueError("appended K/V batch or head count is incompatible")
        if keys.shape[3] != self.head_dim or keys.shape[2] <= 0:
            raise ValueError("appended K/V token/head dimensions are incompatible")
        return int(keys.shape[2])

    def _validate_layer_index(self, layer_index: int) -> None:
        if type(layer_index) is not int:
            raise TypeError("layer_index must be an int")
        if not 0 <= layer_index < self.num_layers:
            raise IndexError(f"layer_index out of range: {layer_index}")

    def _validate_slot_ids(self, slot_ids: Sequence[int]) -> tuple[int, ...]:
        if isinstance(slot_ids, (str, bytes)) or not isinstance(slot_ids, Sequence):
            raise TypeError("slot_ids must be a sequence of ints")
        normalized = tuple(slot_ids)
        if not normalized or len(set(normalized)) != len(normalized):
            raise ValueError("slot_ids must be non-empty and unique")
        for request_id in normalized:
            if type(request_id) is not int:
                raise TypeError("every request id must be an int")
            if request_id not in self._states:
                raise RuntimeError(f"cache request state {request_id} is not leased")
        return normalized


@dataclass(frozen=True)
class PrefixCacheEntry:
    prompt_token_ids: tuple[int, ...]
    next_token_id: int
    full_block_ids: tuple[int, ...]
    tail_keys: torch.Tensor | None
    tail_values: torch.Tensor | None

    @property
    def token_count(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def physical_bytes(self) -> int:
        return sum(
            tensor.numel() * tensor.element_size()
            for tensor in (self.tail_keys, self.tail_values)
            if tensor is not None
        )


@dataclass(frozen=True)
class PrefixCacheMetrics:
    entries: int
    cached_tokens: int
    hits: int
    misses: int
    evictions: int
    tail_physical_bytes: int
    single_hit_rejections: int


class ExactPrefixCache:
    """Capacity-bounded exact prompt KV cache with block-safe restoration."""

    def __init__(self, cache: PagedKVCacheStorage, capacity_tokens: int) -> None:
        if not isinstance(cache, PagedKVCacheStorage):
            raise TypeError("ExactPrefixCache requires PagedKVCacheStorage")
        if type(capacity_tokens) is not int or capacity_tokens <= 0:
            raise ValueError("capacity_tokens must be a positive int")
        self.cache = cache
        self.capacity_tokens = capacity_tokens
        self._entries: OrderedDict[tuple[int, ...], PrefixCacheEntry] = OrderedDict()
        self._seen_once: OrderedDict[tuple[int, ...], None] = OrderedDict()
        self._cached_tokens = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._single_hit_rejections = 0

    def restore(
        self,
        prompt_token_ids: Sequence[int],
        slot_id: int,
    ) -> PrefixCacheEntry | None:
        key = tuple(prompt_token_ids)
        entry = self._entries.get(key)
        if entry is None:
            self._misses += 1
            return None
        state = self.cache.request_state(slot_id)
        if state.length != 0 or state.block_table.block_ids or state.pending is not None:
            raise RuntimeError("prefix restore requires an empty leased cache state")

        retained = False
        tail_blocks: tuple[int, ...] = ()
        try:
            if entry.full_block_ids:
                self.cache.allocator.retain(entry.full_block_ids)
                retained = True
            if entry.tail_keys is not None:
                tail_blocks = self.cache.allocator.allocate(1)
            state.block_table.extend((*entry.full_block_ids, *tail_blocks))
            if tail_blocks:
                tail_block = tail_blocks[0]
                tail_length = entry.tail_keys.shape[2]
                self.cache.pool.keys[:, tail_block, :, :tail_length, :].copy_(
                    entry.tail_keys
                )
                self.cache.pool.values[:, tail_block, :, :tail_length, :].copy_(
                    entry.tail_values
                )
            state.length = entry.token_count
        except Exception:
            state.block_table.truncate(0)
            if tail_blocks:
                self.cache.allocator.free(tail_blocks)
            if retained:
                self.cache.allocator.free(entry.full_block_ids)
            raise
        self._entries.move_to_end(key)
        self._hits += 1
        return entry

    def insert(
        self,
        prompt_token_ids: Sequence[int],
        slot_id: int,
        next_token_id: int,
    ) -> bool:
        key = tuple(prompt_token_ids)
        if not key or len(key) > self.capacity_tokens:
            return False
        if key not in self._seen_once:
            self._seen_once[key] = None
            self._single_hit_rejections += 1
            while len(self._seen_once) > self.capacity_tokens:
                self._seen_once.popitem(last=False)
            return False
        self._seen_once.pop(key)
        state = self.cache.request_state(slot_id)
        if state.length != len(key) or state.pending is not None:
            raise RuntimeError("prefix insertion requires committed prompt KV")
        full_count, tail_length = divmod(len(key), self.cache.block_size)
        full_block_ids = tuple(state.block_table.block_ids[:full_count])
        tail_keys = None
        tail_values = None
        if tail_length:
            tail_block = state.block_table.block_ids[full_count]
            tail_keys = self.cache.pool.keys[
                :, tail_block, :, :tail_length, :
            ].clone()
            tail_values = self.cache.pool.values[
                :, tail_block, :, :tail_length, :
            ].clone()
        if full_block_ids:
            self.cache.allocator.retain(full_block_ids)
        entry = PrefixCacheEntry(
            prompt_token_ids=key,
            next_token_id=next_token_id,
            full_block_ids=full_block_ids,
            tail_keys=tail_keys,
            tail_values=tail_values,
        )
        previous = self._entries.pop(key, None)
        if previous is not None:
            self._release_entry(previous)
            self._cached_tokens -= previous.token_count
        self._entries[key] = entry
        self._cached_tokens += entry.token_count
        self._evict_to_capacity()
        return key in self._entries

    def clear(self) -> None:
        for entry in self._entries.values():
            self._release_entry(entry)
        self._entries.clear()
        self._seen_once.clear()
        self._cached_tokens = 0

    def metrics(self) -> PrefixCacheMetrics:
        return PrefixCacheMetrics(
            entries=len(self._entries),
            cached_tokens=self._cached_tokens,
            hits=self._hits,
            misses=self._misses,
            evictions=self._evictions,
            tail_physical_bytes=sum(
                entry.physical_bytes for entry in self._entries.values()
            ),
            single_hit_rejections=self._single_hit_rejections,
        )

    def _evict_to_capacity(self) -> None:
        while self._cached_tokens > self.capacity_tokens:
            _, entry = self._entries.popitem(last=False)
            self._release_entry(entry)
            self._cached_tokens -= entry.token_count
            self._evictions += 1

    def _release_entry(self, entry: PrefixCacheEntry) -> None:
        if entry.full_block_ids:
            self.cache.allocator.free(entry.full_block_ids)
