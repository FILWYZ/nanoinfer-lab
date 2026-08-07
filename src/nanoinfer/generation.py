"""Greedy generation state machine built on Prefill and Decode."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import torch

from .executor import ReferenceExecutor


class FinishReason(str, Enum):
    EOS = "eos"
    LENGTH = "length"


@dataclass(frozen=True)
class GenerationConfig:
    max_new_tokens: int
    eos_token_id: int | None = None
    pad_token_id: int | None = None

    def validate(self, vocab_size: int) -> None:
        if type(self.max_new_tokens) is not int:
            raise TypeError("max_new_tokens must be an int")
        if self.max_new_tokens < 0:
            raise ValueError("max_new_tokens must be greater than or equal to 0")
        for name, token_id in (
            ("eos_token_id", self.eos_token_id),
            ("pad_token_id", self.pad_token_id),
        ):
            if token_id is not None:
                if type(token_id) is not int:
                    raise TypeError(f"{name} must be an int or None")
                if not 0 <= token_id < vocab_size:
                    raise ValueError(
                        f"{name} must satisfy 0 <= id < vocab_size, got {token_id}"
                    )
        if self.eos_token_id is not None and self.pad_token_id is None:
            raise ValueError("pad_token_id is required when eos_token_id is set")


@dataclass(frozen=True)
class GenerationResult:
    sequences: torch.Tensor
    sequence_lengths: torch.Tensor
    finish_reasons: tuple[FinishReason, ...]
    steps_executed: int
    cache_lengths: tuple[tuple[int, ...], ...]


def greedy_generate(
    executor: ReferenceExecutor,
    input_ids: torch.Tensor,
    config: GenerationConfig,
) -> GenerationResult:
    if not isinstance(executor, ReferenceExecutor):
        raise TypeError("executor must be a ReferenceExecutor")
    if not isinstance(config, GenerationConfig):
        raise TypeError("config must be a GenerationConfig")
    config.validate(executor.model.config.vocab_size)
    executor.validate_runtime_input(input_ids)
    if input_ids.dtype != torch.long:
        raise TypeError("input_ids must have dtype torch.long")
    if input_ids.device != next(executor.model.parameters()).device:
        raise ValueError("input_ids and model parameters must share a device")
    batch_size, prompt_length = input_ids.shape
    if prompt_length + config.max_new_tokens > executor.runtime.max_sequence_length:
        raise ValueError(
            "prompt length plus max_new_tokens exceeds runtime capacity, "
            f"got prompt_length={prompt_length}, "
            f"max_new_tokens={config.max_new_tokens}, "
            f"capacity={executor.runtime.max_sequence_length}"
        )

    sequences = input_ids.clone()
    sequence_lengths = torch.full(
        (batch_size,),
        prompt_length,
        device=input_ids.device,
        dtype=torch.long,
    )
    if config.eos_token_id is None:
        finished = torch.zeros(batch_size, device=input_ids.device, dtype=torch.bool)
    else:
        finished = input_ids[:, -1].eq(config.eos_token_id)
    if config.max_new_tokens == 0 or bool(finished.all().item()):
        reasons = tuple(
            FinishReason.EOS if bool(value) else FinishReason.LENGTH
            for value in finished.cpu()
        )
        return GenerationResult(
            sequences=sequences,
            sequence_lengths=sequence_lengths,
            finish_reasons=reasons,
            steps_executed=0,
            cache_lengths=(),
        )

    slot_ids = executor.lease_slots(batch_size)
    cache_lengths: list[tuple[int, ...]] = []
    steps_executed = 0
    try:
        prefill = executor.prefill(input_ids, slot_ids)
        cache_lengths.append(prefill.cache.lengths)
        last_logits = prefill.last_logits

        for step in range(config.max_new_tokens):
            active = ~finished
            next_tokens = last_logits.argmax(dim=-1)
            if config.eos_token_id is not None:
                next_tokens = torch.where(
                    active,
                    next_tokens,
                    torch.full_like(next_tokens, config.pad_token_id),
                )

            sequences = torch.cat((sequences, next_tokens[:, None]), dim=1)
            sequence_lengths = sequence_lengths + active.to(torch.long)
            steps_executed += 1
            if config.eos_token_id is not None:
                finished = finished | (active & next_tokens.eq(config.eos_token_id))

            if bool(finished.all().item()) or step + 1 == config.max_new_tokens:
                break
            decoded = executor.decode(
                next_tokens[:, None],
                slot_ids,
                trusted_token_ids=True,
            )
            cache_lengths.append(decoded.cache.lengths)
            last_logits = decoded.last_logits
    finally:
        executor.release_slots(slot_ids)

    reasons = tuple(
        FinishReason.EOS if bool(value) else FinishReason.LENGTH
        for value in finished.cpu()
    )
    return GenerationResult(
        sequences=sequences,
        sequence_lengths=sequence_lengths,
        finish_reasons=reasons,
        steps_executed=steps_executed,
        cache_lengths=tuple(cache_lengths),
    )
