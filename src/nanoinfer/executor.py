"""Execution entry points separated from model tensor math."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .cache import CacheSnapshot, KVCacheBackend, KVCacheStorage
from .config import RuntimeConfig
from .model import NanoInferModel
from .paged_cache import PagedKVCacheStorage


@dataclass(frozen=True)
class CachedForwardOutput:
    logits: torch.Tensor
    last_logits: torch.Tensor
    cache: CacheSnapshot


class ReferenceExecutor:
    def __init__(self, model: NanoInferModel, runtime: RuntimeConfig) -> None:
        if not isinstance(model, NanoInferModel):
            raise TypeError("model must be a NanoInferModel")
        if not isinstance(runtime, RuntimeConfig):
            raise TypeError("runtime must be a RuntimeConfig")
        self.model = model
        self.runtime = runtime
        self.model.eval()
        parameter = next(model.parameters())
        cache_type: type[KVCacheBackend]
        if runtime.cache_backend == "fixed":
            cache_type = KVCacheStorage
        elif runtime.cache_backend == "paged":
            cache_type = PagedKVCacheStorage
        else:
            raise ValueError(f"unknown cache backend: {runtime.cache_backend!r}")
        self.cache = cache_type(
            model.config,
            runtime,
            device=parameter.device,
            dtype=parameter.dtype,
        )

    def lease_slots(self, count: int) -> tuple[int, ...]:
        return self.cache.lease(count)

    def release_slots(self, slot_ids: tuple[int, ...]) -> None:
        self.cache.release(slot_ids)

    def forward_full_prefix(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.validate_runtime_input(input_ids)
        if input_ids.shape[0] > self.runtime.max_batch_size:
            raise ValueError("batch size exceeds runtime max_batch_size")
        if input_ids.shape[1] > self.runtime.max_sequence_length:
            raise ValueError("sequence length exceeds runtime capacity")
        with torch.inference_mode():
            return self.model.forward_full_prefix(
                input_ids,
                position_ids,
                attention_backend=self.runtime.attention_backend,
            )

    def prefill(
        self,
        input_ids: torch.Tensor,
        slot_ids: tuple[int, ...],
        *,
        last_token_only: bool = False,
    ) -> CachedForwardOutput:
        if type(last_token_only) is not bool:
            raise TypeError("last_token_only must be a bool")
        self.validate_runtime_input(input_ids)
        if self.cache.common_length(slot_ids) != 0:
            raise ValueError("prefill requires empty cache slots")
        return self._forward_cached(
            input_ids,
            slot_ids,
            validate_token_values=True,
            last_token_only=last_token_only,
        )

    def decode(
        self,
        next_token_ids: torch.Tensor,
        slot_ids: tuple[int, ...],
        *,
        trusted_token_ids: bool = False,
    ) -> CachedForwardOutput:
        if type(trusted_token_ids) is not bool:
            raise TypeError("trusted_token_ids must be a bool")
        self.validate_runtime_input(next_token_ids)
        if next_token_ids.shape[1] != 1:
            raise ValueError("decode requires next_token_ids shaped [B,1]")
        if self.cache.common_length(slot_ids) <= 0:
            raise ValueError("decode requires a non-empty prefilled cache")
        return self._forward_cached(
            next_token_ids,
            slot_ids,
            validate_token_values=not trusted_token_ids,
        )

    def extend_prefill(
        self,
        input_ids: torch.Tensor,
        slot_ids: tuple[int, ...],
        *,
        last_token_only: bool = True,
    ) -> CachedForwardOutput:
        """Append a non-initial prompt chunk to equally advanced requests."""

        if type(last_token_only) is not bool:
            raise TypeError("last_token_only must be a bool")
        self.validate_runtime_input(input_ids)
        if self.cache.common_length(slot_ids) <= 0:
            raise ValueError("extend_prefill requires a non-empty cache")
        return self._forward_cached(
            input_ids,
            slot_ids,
            validate_token_values=True,
            last_token_only=last_token_only,
        )

    def _forward_cached(
        self,
        input_ids: torch.Tensor,
        slot_ids: tuple[int, ...],
        *,
        validate_token_values: bool,
        last_token_only: bool = False,
    ) -> CachedForwardOutput:
        if len(slot_ids) != input_ids.shape[0]:
            raise ValueError("one cache slot is required for every batch row")
        current_length = self.cache.common_length(slot_ids)
        if current_length + input_ids.shape[1] > self.runtime.max_sequence_length:
            raise RuntimeError("cached execution exceeds runtime cache capacity")
        with torch.inference_mode():
            logits = self.model.forward_with_cache(
                input_ids,
                self.cache,
                slot_ids,
                attention_backend=self.runtime.attention_backend,
                validate_token_values=validate_token_values,
                last_token_only=last_token_only,
            )
        return CachedForwardOutput(
            logits=logits,
            last_logits=logits[:, -1, :],
            cache=self.cache.snapshot(slot_ids),
        )

    def validate_runtime_input(self, input_ids: torch.Tensor) -> None:
        if not isinstance(input_ids, torch.Tensor):
            raise TypeError("input_ids must be a torch.Tensor")
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [B,T]")
        if input_ids.shape[0] > self.runtime.max_batch_size:
            raise ValueError("batch size exceeds runtime max_batch_size")
        if input_ids.shape[1] > self.runtime.max_sequence_length:
            raise ValueError("sequence length exceeds runtime capacity")
