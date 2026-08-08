"""Contiguous fixed-slot KV cache with explicit leasing and lengths."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from .config import ModelConfig, RuntimeConfig


@dataclass(frozen=True)
class CacheSnapshot:
    slot_ids: tuple[int, ...]
    lengths: tuple[int, ...]


@dataclass(frozen=True)
class KVCacheMetrics:
    """Backend-independent capacity counters for admission and observability."""

    backend: str
    total_capacity_tokens: int
    allocated_capacity_tokens: int
    used_tokens: int
    free_capacity_tokens: int
    total_blocks: int
    allocated_blocks: int
    free_blocks: int
    utilization: float
    reservation_efficiency: float
    physical_bytes: int


class KVCacheBackend:
    """Marker base for cache backends accepted by the model hot path."""


class KVCacheStorage(KVCacheBackend):
    """Own K/V tensors shaped [L, slots, Hkv, Tmax, D]."""

    def __init__(
        self,
        model_config: ModelConfig,
        runtime_config: RuntimeConfig,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.num_layers = model_config.num_hidden_layers
        self.num_slots = runtime_config.max_batch_size
        self.num_kv_heads = model_config.num_key_value_heads
        self.max_sequence_length = runtime_config.max_sequence_length
        self.head_dim = model_config.head_dim
        shape = (
            self.num_layers,
            self.num_slots,
            self.num_kv_heads,
            self.max_sequence_length,
            self.head_dim,
        )
        self.keys = torch.empty(shape, device=device, dtype=dtype)
        self.values = torch.empty(shape, device=device, dtype=dtype)
        self._slot_indices = torch.arange(
            self.num_slots,
            device=device,
            dtype=torch.long,
        )
        self._position_indices = torch.arange(
            self.max_sequence_length,
            device=device,
            dtype=torch.long,
        )
        self._leased = [False] * self.num_slots
        self._lengths = [0] * self.num_slots

    @property
    def device(self) -> torch.device:
        return self.keys.device

    @property
    def dtype(self) -> torch.dtype:
        return self.keys.dtype

    def lease(self, count: int) -> tuple[int, ...]:
        if type(count) is not int or count <= 0:
            raise ValueError("lease count must be a positive int")
        available = [index for index, leased in enumerate(self._leased) if not leased]
        if len(available) < count:
            raise RuntimeError(
                f"insufficient free cache slots: requested={count}, "
                f"available={len(available)}"
            )
        selected = tuple(available[:count])
        for slot_id in selected:
            self._leased[slot_id] = True
            self._lengths[slot_id] = 0
        return selected

    def release(self, slot_ids: Sequence[int]) -> None:
        normalized = self._validate_slot_ids(slot_ids, require_leased=True)
        for slot_id in normalized:
            self._leased[slot_id] = False
            self._lengths[slot_id] = 0

    def snapshot(self, slot_ids: Sequence[int]) -> CacheSnapshot:
        normalized = self._validate_slot_ids(slot_ids, require_leased=True)
        return CacheSnapshot(
            slot_ids=normalized,
            lengths=tuple(self._lengths[slot_id] for slot_id in normalized),
        )

    def common_length(self, slot_ids: Sequence[int]) -> int:
        snapshot = self.snapshot(slot_ids)
        if len(set(snapshot.lengths)) != 1:
            raise ValueError(
                "the current batched path requires equal cache lengths, "
                f"got {snapshot.lengths}"
            )
        return snapshot.lengths[0]

    def read_layer(
        self,
        layer_index: int,
        slot_ids: Sequence[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return logical K/V prefixes, using views for contiguous slots.

        Advanced indexing materializes a copy. The fixed-slot allocator usually
        returns monotonically contiguous slots, so that common path can use
        ``narrow`` and expose the existing cache storage directly. The fallback
        first crops the logical token range and only then gathers non-contiguous
        slots, avoiding a copy of the unused ``Tmax`` capacity.
        """
        self._validate_layer_index(layer_index)
        normalized = self._validate_slot_ids(slot_ids, require_leased=True)
        length = self.common_length(normalized)
        return self._read_layer_prefix(layer_index, normalized, length)

    def _read_layer_prefix(
        self,
        layer_index: int,
        normalized: tuple[int, ...],
        length: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        layer_keys = self.keys[layer_index]
        layer_values = self.values[layer_index]
        first_slot = normalized[0]
        contiguous = normalized == tuple(
            range(first_slot, first_slot + len(normalized))
        )
        if contiguous:
            keys = layer_keys.narrow(0, first_slot, len(normalized))
            values = layer_values.narrow(0, first_slot, len(normalized))
            return (
                keys.narrow(2, 0, length),
                values.narrow(2, 0, length),
            )

        index = torch.tensor(normalized, device=self.device, dtype=torch.long)
        logical_keys = layer_keys.narrow(2, 0, length)
        logical_values = layer_values.narrow(2, 0, length)
        return (
            logical_keys.index_select(0, index),
            logical_values.index_select(0, index),
        )

    def layer_storage(
        self,
        layer_index: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Expose one layer's physical storage to a fused append operator."""

        self._validate_layer_index(layer_index)
        return self.keys[layer_index], self.values[layer_index]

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
        """Apply RoPE and stage K/V through the fixed-slot fused operator."""

        from .ops import rope_kv_append

        key_storage, value_storage = self.layer_storage(layer_index)
        rotated_queries = rope_kv_append(
            queries,
            keys,
            values,
            cos_cache,
            sin_cache,
            position_ids,
            key_storage,
            value_storage,
            tuple(slot_ids),
            start=expected_start,
            slot_indices=slot_indices,
            rope_style=rope_style,
        )
        cached_keys, cached_values = self.read_staged_layer(
            layer_index,
            slot_ids,
            expected_start=expected_start,
            append_length=int(keys.shape[2]),
        )
        return rotated_queries, cached_keys, cached_values

    def slot_index_tensor(self, slot_ids: Sequence[int]) -> torch.Tensor:
        """Return reusable device slot indices; contiguous slots are a view."""

        normalized = self._validate_slot_ids(slot_ids, require_leased=True)
        first_slot = normalized[0]
        contiguous = normalized == tuple(
            range(first_slot, first_slot + len(normalized))
        )
        if contiguous:
            return self._slot_indices.narrow(0, first_slot, len(normalized))
        return torch.tensor(normalized, device=self.device, dtype=torch.long)

    def position_tensor(
        self,
        *,
        start: int,
        length: int,
        batch_size: int,
    ) -> torch.Tensor:
        """Return a zero-copy [B,T] view of reusable absolute positions."""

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
        return self._position_indices.narrow(0, start, length).expand(
            batch_size,
            -1,
        )

    def read_staged_layer(
        self,
        layer_index: int,
        slot_ids: Sequence[int],
        *,
        expected_start: int,
        append_length: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Read a physical prefix after an operator stages K/V into storage."""

        self._validate_layer_index(layer_index)
        normalized = self._validate_slot_ids(slot_ids, require_leased=True)
        self._validate_expected_start(normalized, expected_start)
        if type(append_length) is not int or append_length <= 0:
            raise ValueError("append_length must be a positive int")
        end = self._validate_append_capacity(expected_start, append_length)
        return self._read_layer_prefix(layer_index, normalized, end)

    def stage_layer(
        self,
        layer_index: int,
        slot_ids: Sequence[int],
        *,
        expected_start: int,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write one layer physically without committing logical lengths.

        The returned prefix includes the staged K/V. If a later layer fails,
        logical lengths remain unchanged, so partial physical writes are not
        visible through the normal ``read_layer`` path and can be overwritten
        safely by a retry.
        """

        self._validate_layer_index(layer_index)
        normalized = self._validate_slot_ids(slot_ids, require_leased=True)
        self._validate_expected_start(normalized, expected_start)
        append_length = self._validate_append_pair(
            layer_index,
            normalized,
            keys,
            values,
        )
        end = self._validate_append_capacity(expected_start, append_length)
        first_slot = normalized[0]
        contiguous = normalized == tuple(
            range(first_slot, first_slot + len(normalized))
        )

        with torch.no_grad():
            if contiguous:
                key_target = self.keys[layer_index].narrow(
                    0,
                    first_slot,
                    len(normalized),
                ).narrow(2, expected_start, append_length)
                value_target = self.values[layer_index].narrow(
                    0,
                    first_slot,
                    len(normalized),
                ).narrow(2, expected_start, append_length)
                key_target.copy_(keys)
                value_target.copy_(values)
            else:
                for batch_index, slot_id in enumerate(normalized):
                    self.keys[
                        layer_index,
                        slot_id,
                        :,
                        expected_start:end,
                        :,
                    ].copy_(keys[batch_index])
                    self.values[
                        layer_index,
                        slot_id,
                        :,
                        expected_start:end,
                        :,
                    ].copy_(values[batch_index])
        return self._read_layer_prefix(layer_index, normalized, end)

    def commit_append(
        self,
        slot_ids: Sequence[int],
        *,
        expected_start: int,
        append_length: int,
    ) -> CacheSnapshot:
        """Atomically publish a previously staged append to logical readers."""

        normalized = self._validate_slot_ids(slot_ids, require_leased=True)
        self._validate_expected_start(normalized, expected_start)
        if type(append_length) is not int or append_length <= 0:
            raise ValueError("append_length must be a positive int")
        end = self._validate_append_capacity(expected_start, append_length)
        for slot_id in normalized:
            self._lengths[slot_id] = end
        return self.snapshot(normalized)

    def abort_append(
        self,
        slot_ids: Sequence[int],
        *,
        expected_start: int,
    ) -> None:
        """Discard staged visibility; fixed physical writes are overwritten later."""

        normalized = self._validate_slot_ids(slot_ids, require_leased=True)
        self._validate_expected_start(normalized, expected_start)

    def metrics(self) -> KVCacheMetrics:
        total = self.num_slots * self.max_sequence_length
        leased = sum(self._leased)
        allocated = leased * self.max_sequence_length
        used = sum(
            length for length, is_leased in zip(self._lengths, self._leased) if is_leased
        )
        physical_bytes = (
            self.keys.numel() * self.keys.element_size()
            + self.values.numel() * self.values.element_size()
        )
        return KVCacheMetrics(
            backend="fixed",
            total_capacity_tokens=total,
            allocated_capacity_tokens=allocated,
            used_tokens=used,
            free_capacity_tokens=total - allocated,
            total_blocks=self.num_slots,
            allocated_blocks=leased,
            free_blocks=self.num_slots - leased,
            utilization=used / total if total else 0.0,
            reservation_efficiency=used / allocated if allocated else 0.0,
            physical_bytes=physical_bytes,
        )

    def append_all_layers(
        self,
        slot_ids: Sequence[int],
        *,
        expected_start: int,
        layer_keys: Sequence[torch.Tensor],
        layer_values: Sequence[torch.Tensor],
    ) -> CacheSnapshot:
        normalized = self._validate_slot_ids(slot_ids, require_leased=True)
        self._validate_expected_start(normalized, expected_start)
        if len(layer_keys) != self.num_layers or len(layer_values) != self.num_layers:
            raise ValueError("one K/V tensor is required for every model layer")

        append_length: int | None = None
        for layer_index, (keys, values) in enumerate(zip(layer_keys, layer_values)):
            current_append = self._validate_append_pair(
                layer_index,
                normalized,
                keys,
                values,
            )
            if append_length is None:
                append_length = current_append
            elif append_length != current_append:
                raise ValueError("all layers must append the same token count")

        if append_length is None:
            raise ValueError("no layer tensors were provided")
        self._validate_append_capacity(expected_start, append_length)
        for layer_index, (keys, values) in enumerate(zip(layer_keys, layer_values)):
            self.stage_layer(
                layer_index,
                normalized,
                expected_start=expected_start,
                keys=keys,
                values=values,
            )
        return self.commit_append(
            normalized,
            expected_start=expected_start,
            append_length=append_length,
        )

    def _validate_expected_start(
        self,
        normalized: tuple[int, ...],
        expected_start: int,
    ) -> None:
        if type(expected_start) is not int or expected_start < 0:
            raise ValueError("expected_start must be a non-negative int")
        if self.common_length(normalized) != expected_start:
            raise RuntimeError("cache length changed before append commit")

    def _validate_append_pair(
        self,
        layer_index: int,
        normalized: tuple[int, ...],
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> int:
        for name, tensor in (("keys", keys), ("values", values)):
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"layer {layer_index} {name} must be a Tensor")
            if tensor.device != self.device or tensor.dtype != self.dtype:
                raise ValueError(
                    f"layer {layer_index} {name} must match cache device/dtype"
                )
        if keys.shape != values.shape:
            raise ValueError(f"layer {layer_index} K/V shapes must match")
        if keys.ndim != 4:
            raise ValueError("appended K/V must have shape [B,Hkv,T,D]")
        expected_prefix = (len(normalized), self.num_kv_heads)
        if tuple(keys.shape[:2]) != expected_prefix or keys.shape[3] != self.head_dim:
            raise ValueError(
                f"layer {layer_index} K/V shape is incompatible with cache: "
                f"got {tuple(keys.shape)}"
            )
        append_length = int(keys.shape[2])
        if append_length <= 0:
            raise ValueError("append length must be greater than 0")
        return append_length

    def _validate_append_capacity(self, expected_start: int, append_length: int) -> int:
        end = expected_start + append_length
        if end > self.max_sequence_length:
            raise RuntimeError(
                "KV cache capacity exceeded: "
                f"end={end}, capacity={self.max_sequence_length}"
            )
        return end

    def _validate_layer_index(self, layer_index: int) -> None:
        if type(layer_index) is not int:
            raise TypeError("layer_index must be an int")
        if not 0 <= layer_index < self.num_layers:
            raise IndexError(f"layer_index out of range: {layer_index}")

    def _validate_slot_ids(
        self,
        slot_ids: Sequence[int],
        *,
        require_leased: bool,
    ) -> tuple[int, ...]:
        if isinstance(slot_ids, (str, bytes)) or not isinstance(slot_ids, Sequence):
            raise TypeError("slot_ids must be a sequence of ints")
        normalized = tuple(slot_ids)
        if not normalized:
            raise ValueError("slot_ids must not be empty")
        if len(set(normalized)) != len(normalized):
            raise ValueError("slot_ids must be unique")
        for slot_id in normalized:
            if type(slot_id) is not int:
                raise TypeError("every slot id must be an int")
            if not 0 <= slot_id < self.num_slots:
                raise IndexError(f"cache slot out of range: {slot_id}")
            if require_leased and not self._leased[slot_id]:
                raise RuntimeError(f"cache slot {slot_id} is not leased")
        return normalized
