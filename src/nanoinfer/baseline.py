"""End-to-end MiniMind oracle versus NanoInfer candidate baseline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch

from .comparison import ComparisonReport, compare_tensors
from .config import ModelConfig, NanoInferConfig, RuntimeConfig
from .executor import ReferenceExecutor
from .model import NanoInferModel
from .weights import LoadReport, load_minimind_weights_strict


@dataclass(frozen=True)
class BaselineResult:
    config: NanoInferConfig
    load_report: LoadReport
    comparison: ComparisonReport
    input_ids: tuple[tuple[int, ...], ...]
    oracle_next_tokens: tuple[int, ...]
    candidate_next_tokens: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": {
                "model": asdict(self.config.model),
                "runtime": asdict(self.config.runtime),
            },
            "load_report": self.load_report.to_dict(),
            "comparison": self.comparison.to_dict(),
            "input_ids": [list(row) for row in self.input_ids],
            "oracle_next_tokens": list(self.oracle_next_tokens),
            "candidate_next_tokens": list(self.candidate_next_tokens),
        }


@dataclass(frozen=True)
class CachedBaselineResult:
    config: NanoInferConfig
    load_report: LoadReport
    comparisons: tuple[ComparisonReport, ...]
    cache_lengths: tuple[tuple[int, ...], ...]
    generated_tokens: tuple[tuple[int, ...], ...]
    slots_released_and_reusable: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": {
                "model": asdict(self.config.model),
                "runtime": asdict(self.config.runtime),
            },
            "load_report": self.load_report.to_dict(),
            "comparisons": [report.to_dict() for report in self.comparisons],
            "cache_lengths": [list(lengths) for lengths in self.cache_lengths],
            "generated_tokens": [list(row) for row in self.generated_tokens],
            "slots_released_and_reusable": self.slots_released_and_reusable,
        }


def torch_dtype_from_name(name: str) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    try:
        return mapping[name]
    except KeyError as error:
        raise ValueError(f"unknown runtime dtype: {name!r}") from error


def run_minimind_reference_baseline(
    oracle: torch.nn.Module,
    *,
    minimind_config: dict[str, Any],
    model_options: dict[str, Any],
    input_ids: torch.Tensor,
    device: str,
    dtype: str,
    attention_backend: str,
) -> BaselineResult:
    model_config = ModelConfig.from_minimind(minimind_config, model_options)
    runtime = RuntimeConfig(
        device=device,
        dtype=dtype,
        max_batch_size=input_ids.shape[0],
        max_sequence_length=model_config.max_position_embeddings,
        cache_capacity_tokens=(
            input_ids.shape[0] * model_config.max_position_embeddings
        ),
        attention_backend=attention_backend,
    )
    config = NanoInferConfig(model=model_config, runtime=runtime)
    config.validate_for_startup()
    config.validate_environment()

    target_device = torch.device(device)
    target_dtype = torch_dtype_from_name(dtype)
    oracle = oracle.eval().to(device=target_device, dtype=target_dtype)
    candidate = NanoInferModel(model_config).eval().to(
        device=target_device,
        dtype=target_dtype,
    )
    load_report = load_minimind_weights_strict(
        candidate,
        oracle.state_dict(),
    )
    executor = ReferenceExecutor(candidate, runtime)
    input_ids = input_ids.to(device=target_device, dtype=torch.long)
    with torch.inference_mode():
        oracle_logits = oracle(
            input_ids,
            attention_implementation=attention_backend,
        )
        candidate_logits = executor.forward_full_prefix(input_ids)

    tolerance = 1e-6 if target_dtype == torch.float32 else 2e-3
    comparison = compare_tensors(
        "full_prefix_logits",
        oracle_logits,
        candidate_logits,
        atol=tolerance,
        rtol=tolerance,
        compare_greedy_tokens=True,
    )
    comparison.raise_if_failed()
    oracle_next = oracle_logits[:, -1, :].argmax(dim=-1)
    candidate_next = candidate_logits[:, -1, :].argmax(dim=-1)
    return BaselineResult(
        config=config,
        load_report=load_report,
        comparison=comparison,
        input_ids=tuple(tuple(int(value) for value in row) for row in input_ids.cpu()),
        oracle_next_tokens=tuple(int(value) for value in oracle_next.cpu()),
        candidate_next_tokens=tuple(int(value) for value in candidate_next.cpu()),
    )


def run_minimind_cached_baseline(
    oracle: torch.nn.Module,
    *,
    minimind_config: dict[str, Any],
    model_options: dict[str, Any],
    prompt_ids: torch.Tensor,
    decode_steps: int,
    device: str,
    dtype: str,
    attention_backend: str,
) -> CachedBaselineResult:
    if type(decode_steps) is not int or decode_steps <= 0:
        raise ValueError("decode_steps must be a positive int")
    model_config = ModelConfig.from_minimind(minimind_config, model_options)
    if prompt_ids.shape[1] + decode_steps > model_config.max_position_embeddings:
        raise ValueError("prompt plus decode_steps exceeds model capacity")
    runtime = RuntimeConfig(
        device=device,
        dtype=dtype,
        max_batch_size=prompt_ids.shape[0],
        max_sequence_length=model_config.max_position_embeddings,
        cache_capacity_tokens=(
            prompt_ids.shape[0] * model_config.max_position_embeddings
        ),
        attention_backend=attention_backend,
    )
    config = NanoInferConfig(model=model_config, runtime=runtime)
    config.validate_for_startup()
    config.validate_environment()

    target_device = torch.device(device)
    target_dtype = torch_dtype_from_name(dtype)
    oracle = oracle.eval().to(device=target_device, dtype=target_dtype)
    candidate = NanoInferModel(model_config).eval().to(
        device=target_device,
        dtype=target_dtype,
    )
    load_report = load_minimind_weights_strict(candidate, oracle.state_dict())
    executor = ReferenceExecutor(candidate, runtime)
    slots = executor.lease_slots(prompt_ids.shape[0])
    tokens = prompt_ids.to(device=target_device, dtype=torch.long)
    # Cached execution changes GEMM/attention shapes relative to full-prefix
    # execution, so round-off is expected even with identical mathematics.
    tolerance = 5e-6 if target_dtype == torch.float32 else 5e-3
    comparisons: list[ComparisonReport] = []
    cache_lengths: list[tuple[int, ...]] = []

    with torch.inference_mode():
        oracle_logits = oracle(
            tokens,
            attention_implementation=attention_backend,
        )
    prefill = executor.prefill(tokens, slots)
    prefill_report = compare_tensors(
        "prefill_logits",
        oracle_logits,
        prefill.logits,
        atol=tolerance,
        rtol=tolerance,
        compare_greedy_tokens=True,
    )
    prefill_report.raise_if_failed()
    comparisons.append(prefill_report)
    cache_lengths.append(prefill.cache.lengths)

    next_tokens = oracle_logits[:, -1, :].argmax(dim=-1)
    for step in range(1, decode_steps + 1):
        tokens = torch.cat((tokens, next_tokens[:, None]), dim=1)
        decoded = executor.decode(next_tokens[:, None], slots)
        with torch.inference_mode():
            oracle_logits = oracle(
                tokens,
                attention_implementation=attention_backend,
            )
        report = compare_tensors(
            f"decode_step_{step}_last_logits",
            oracle_logits[:, -1, :],
            decoded.last_logits,
            atol=tolerance,
            rtol=tolerance,
            compare_greedy_tokens=True,
        )
        report.raise_if_failed()
        comparisons.append(report)
        cache_lengths.append(decoded.cache.lengths)
        next_tokens = oracle_logits[:, -1, :].argmax(dim=-1)

    generated = tokens[:, prompt_ids.shape[1] :].cpu()
    executor.release_slots(slots)
    reused = executor.lease_slots(len(slots))
    reusable = reused == slots and executor.cache.snapshot(reused).lengths == (
        0,
    ) * len(slots)
    executor.release_slots(reused)
    return CachedBaselineResult(
        config=config,
        load_report=load_report,
        comparisons=tuple(comparisons),
        cache_lengths=tuple(cache_lengths),
        generated_tokens=tuple(
            tuple(int(value) for value in row) for row in generated
        ),
        slots_released_and_reusable=reusable,
    )
