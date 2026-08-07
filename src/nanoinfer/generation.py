"""Greedy/sampling generation state machine built on Prefill and Decode."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

import torch

from .executor import ReferenceExecutor


class FinishReason(str, Enum):
    EOS = "eos"
    STOP = "stop"
    LENGTH = "length"


@dataclass(frozen=True)
class GenerationConfig:
    max_new_tokens: int
    eos_token_id: int | None = None
    pad_token_id: int | None = None
    eos_token_ids: tuple[int, ...] = ()
    stop_token_sequences: tuple[tuple[int, ...], ...] = ()
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    seed: int | None = None

    @property
    def all_eos_token_ids(self) -> tuple[int, ...]:
        if self.eos_token_id is not None:
            return (self.eos_token_id,)
        return self.eos_token_ids

    def validate(self, vocab_size: int) -> None:
        if type(self.max_new_tokens) is not int:
            raise TypeError("max_new_tokens must be an int")
        if self.max_new_tokens < 0:
            raise ValueError("max_new_tokens must be greater than or equal to 0")
        if self.eos_token_id is not None and self.eos_token_ids:
            raise ValueError("set eos_token_id or eos_token_ids, not both")
        if not isinstance(self.eos_token_ids, tuple):
            raise TypeError("eos_token_ids must be a tuple")
        if not isinstance(self.stop_token_sequences, tuple) or any(
            not isinstance(sequence, tuple)
            for sequence in self.stop_token_sequences
        ):
            raise TypeError("stop_token_sequences must be a tuple of tuples")
        for name, token_id in (("pad_token_id", self.pad_token_id),):
            if token_id is not None:
                if type(token_id) is not int:
                    raise TypeError(f"{name} must be an int or None")
                if not 0 <= token_id < vocab_size:
                    raise ValueError(
                        f"{name} must satisfy 0 <= id < vocab_size, got {token_id}"
                    )
        for name, token_ids in (
            ("eos_token_ids", self.all_eos_token_ids),
            (
                "stop_token_sequences",
                tuple(
                    token_id
                    for sequence in self.stop_token_sequences
                    for token_id in sequence
                ),
            ),
        ):
            if any(type(token_id) is not int for token_id in token_ids):
                raise TypeError(f"{name} must contain ints")
            invalid = tuple(
                token_id
                for token_id in token_ids
                if not 0 <= token_id < vocab_size
            )
            if invalid:
                raise ValueError(
                    f"{name} ids must satisfy 0 <= id < vocab_size, got {invalid}"
                )
        if len(set(self.all_eos_token_ids)) != len(self.all_eos_token_ids):
            raise ValueError("eos token ids must be unique")
        if any(not sequence for sequence in self.stop_token_sequences):
            raise ValueError("stop token sequences must not be empty")
        if len(set(self.stop_token_sequences)) != len(self.stop_token_sequences):
            raise ValueError("stop token sequences must be unique")
        if (self.all_eos_token_ids or self.stop_token_sequences) and (
            self.pad_token_id is None
        ):
            raise ValueError("pad_token_id is required when EOS or Stop is set")
        if isinstance(self.temperature, bool) or not isinstance(
            self.temperature,
            (int, float),
        ):
            raise TypeError("temperature must be a real number")
        if not math.isfinite(float(self.temperature)) or not (
            float(self.temperature) >= 0.0
        ):
            raise ValueError("temperature must be finite and greater than or equal to 0")
        if type(self.top_k) is not int or not 0 <= self.top_k <= vocab_size:
            raise ValueError("top_k must be an int in [0, vocab_size]")
        if isinstance(self.top_p, bool) or not isinstance(self.top_p, (int, float)):
            raise TypeError("top_p must be a real number")
        if not 0.0 < float(self.top_p) <= 1.0:
            raise ValueError("top_p must satisfy 0 < top_p <= 1")
        if isinstance(self.repetition_penalty, bool) or not isinstance(
            self.repetition_penalty,
            (int, float),
        ):
            raise TypeError("repetition_penalty must be a real number")
        if not math.isfinite(float(self.repetition_penalty)) or not (
            float(self.repetition_penalty) > 0.0
        ):
            raise ValueError("repetition_penalty must be finite and greater than 0")
        if self.temperature == 0.0 and (self.top_k != 0 or self.top_p != 1.0):
            raise ValueError("top_k/top_p require temperature > 0")
        if self.seed is not None and (type(self.seed) is not int or self.seed < 0):
            raise ValueError("seed must be a non-negative int or None")


def _apply_repetition_penalty(
    logits: torch.Tensor,
    sequences: torch.Tensor,
    penalty: float,
) -> torch.Tensor:
    if penalty == 1.0:
        return logits
    adjusted = logits.clone()
    for batch_index in range(sequences.shape[0]):
        seen = torch.unique(sequences[batch_index])
        selected = adjusted[batch_index].index_select(0, seen)
        penalized = torch.where(
            selected < 0,
            selected * penalty,
            selected / penalty,
        )
        adjusted[batch_index].index_copy_(0, seen, penalized)
    return adjusted


def sample_next_tokens(
    logits: torch.Tensor,
    sequences: torch.Tensor,
    config: GenerationConfig,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Select one token per row using NanoInfer's ordered sampling policy."""

    if not isinstance(logits, torch.Tensor) or logits.ndim != 2:
        raise ValueError("logits must have shape [B,V]")
    if not isinstance(sequences, torch.Tensor) or sequences.ndim != 2:
        raise ValueError("sequences must have shape [B,T]")
    if logits.shape[0] != sequences.shape[0]:
        raise ValueError("logits and sequences must share batch size")
    if sequences.dtype != torch.long:
        raise TypeError("sequences must have dtype torch.long")
    if logits.device != sequences.device:
        raise ValueError("logits and sequences must share a device")
    config.validate(logits.shape[-1])
    adjusted = _apply_repetition_penalty(
        logits,
        sequences,
        float(config.repetition_penalty),
    )
    if config.temperature == 0.0:
        return adjusted.argmax(dim=-1)

    adjusted = adjusted / float(config.temperature)
    if config.top_k > 0:
        threshold = torch.topk(adjusted, config.top_k, dim=-1).values[:, -1, None]
        adjusted = adjusted.masked_fill(adjusted < threshold, float("-inf"))
    if config.top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(
            adjusted,
            descending=True,
            dim=-1,
        )
        cumulative = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        remove = cumulative > float(config.top_p)
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        removal_mask = torch.zeros_like(remove).scatter(1, sorted_indices, remove)
        adjusted = adjusted.masked_fill(removal_mask, float("-inf"))
    probabilities = torch.softmax(adjusted, dim=-1)
    return torch.multinomial(probabilities, 1, generator=generator).squeeze(-1)


def _matches_stop_sequence(
    sequence: torch.Tensor,
    length: int,
    stop_sequences: tuple[tuple[int, ...], ...],
) -> bool:
    for stop in stop_sequences:
        if len(stop) > length:
            continue
        suffix = sequence[length - len(stop) : length]
        expected = torch.tensor(stop, device=sequence.device, dtype=torch.long)
        if torch.equal(suffix, expected):
            return True
    return False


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
    eos_token_ids = config.all_eos_token_ids
    finish_reasons: list[FinishReason | None] = [None] * batch_size
    for batch_index in range(batch_size):
        final_prompt_token = int(input_ids[batch_index, -1].item())
        if final_prompt_token in eos_token_ids:
            finish_reasons[batch_index] = FinishReason.EOS
        elif _matches_stop_sequence(
            input_ids[batch_index],
            prompt_length,
            config.stop_token_sequences,
        ):
            finish_reasons[batch_index] = FinishReason.STOP
    finished = torch.tensor(
        [reason is not None for reason in finish_reasons],
        device=input_ids.device,
        dtype=torch.bool,
    )
    if config.max_new_tokens == 0 or bool(finished.all().item()):
        reasons = tuple(reason or FinishReason.LENGTH for reason in finish_reasons)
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
    generator: torch.Generator | None = None
    if config.temperature > 0.0 and config.seed is not None:
        generator = torch.Generator(device=input_ids.device)
        generator.manual_seed(config.seed)
    try:
        prefill = executor.prefill(input_ids, slot_ids)
        cache_lengths.append(prefill.cache.lengths)
        last_logits = prefill.last_logits

        for step in range(config.max_new_tokens):
            active = ~finished
            next_tokens = sample_next_tokens(
                last_logits,
                sequences,
                config,
                generator=generator,
            )
            if eos_token_ids or config.stop_token_sequences:
                next_tokens = torch.where(
                    active,
                    next_tokens,
                    torch.full_like(next_tokens, config.pad_token_id),
                )

            sequences = torch.cat((sequences, next_tokens[:, None]), dim=1)
            sequence_lengths = sequence_lengths + active.to(torch.long)
            steps_executed += 1
            for batch_index in range(batch_size):
                if not bool(active[batch_index].item()):
                    continue
                token_id = int(next_tokens[batch_index].item())
                if token_id in eos_token_ids:
                    finish_reasons[batch_index] = FinishReason.EOS
                elif _matches_stop_sequence(
                    sequences[batch_index],
                    int(sequence_lengths[batch_index].item()),
                    config.stop_token_sequences,
                ):
                    finish_reasons[batch_index] = FinishReason.STOP
            finished = torch.tensor(
                [reason is not None for reason in finish_reasons],
                device=input_ids.device,
                dtype=torch.bool,
            )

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

    reasons = tuple(reason or FinishReason.LENGTH for reason in finish_reasons)
    return GenerationResult(
        sequences=sequences,
        sequence_lengths=sequence_lengths,
        finish_reasons=reasons,
        steps_executed=steps_executed,
        cache_lengths=tuple(cache_lengths),
    )


def generate(
    executor: ReferenceExecutor,
    input_ids: torch.Tensor,
    config: GenerationConfig,
) -> GenerationResult:
    """Public generic name; ``greedy_generate`` remains backward compatible."""

    return greedy_generate(executor, input_ids, config)
