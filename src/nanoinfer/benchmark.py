"""Reproducible generation benchmarks for NanoInfer execution paths."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from statistics import fmean, median
from typing import Literal

import torch

from .executor import ReferenceExecutor


@dataclass(frozen=True)
class BenchmarkWorkload:
    batch_size: int
    prompt_length: int
    output_tokens: int
    warmup_runs: int
    measured_runs: int

    def validate(self, executor: ReferenceExecutor) -> None:
        for name in ("batch_size", "prompt_length", "output_tokens", "measured_runs"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive int")
        if type(self.warmup_runs) is not int or self.warmup_runs < 0:
            raise ValueError("warmup_runs must be a non-negative int")
        if self.batch_size > executor.runtime.max_batch_size:
            raise ValueError("workload batch_size exceeds runtime capacity")
        required_length = self.prompt_length + self.output_tokens - 1
        if required_length > executor.runtime.max_sequence_length:
            raise ValueError("workload prompt plus output exceeds runtime capacity")


@dataclass(frozen=True)
class LatencySummary:
    count: int
    minimum: float
    mean: float
    p50: float
    p95: float
    maximum: float


@dataclass(frozen=True)
class ExecutionBenchmark:
    path: Literal["cached", "full_prefix"]
    ttft_ms: tuple[float, ...]
    tpot_ms: tuple[float, ...]
    generation_ms: tuple[float, ...]
    tokens_per_second: tuple[float, ...]
    peak_transient_memory_bytes: tuple[int, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "path": self.path,
            "raw_samples": {
                "ttft_ms": list(self.ttft_ms),
                "tpot_ms": list(self.tpot_ms),
                "generation_ms": list(self.generation_ms),
                "tokens_per_second": list(self.tokens_per_second),
                "peak_transient_memory_bytes": list(
                    self.peak_transient_memory_bytes
                ),
            },
            "summary": {
                "ttft_ms": asdict(summarize(self.ttft_ms)),
                "tpot_ms": asdict(summarize(self.tpot_ms)),
                "generation_ms": asdict(summarize(self.generation_ms)),
                "tokens_per_second": asdict(summarize(self.tokens_per_second)),
                "peak_transient_memory_bytes": asdict(
                    summarize(self.peak_transient_memory_bytes)
                ),
            },
        }


def _percentile(values: tuple[float, ...], percentile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    fraction = position - lower
    return float(ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction)


def summarize(values: tuple[float, ...] | tuple[int, ...]) -> LatencySummary:
    if not values:
        raise ValueError("cannot summarize an empty sample collection")
    floats = tuple(float(value) for value in values)
    return LatencySummary(
        count=len(floats),
        minimum=min(floats),
        mean=fmean(floats),
        p50=float(median(floats)),
        p95=_percentile(floats, 0.95),
        maximum=max(floats),
    )


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _timed_call(
    operation: Callable[[], torch.Tensor],
    *,
    device: torch.device,
) -> tuple[torch.Tensor, float]:
    _synchronize(device)
    started = time.perf_counter_ns()
    result = operation()
    _synchronize(device)
    elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000.0
    return result, elapsed_ms


def _reset_peak_memory(device: torch.device) -> int:
    if device.type != "cuda":
        return 0
    torch.cuda.synchronize(device)
    baseline = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    return baseline


def _peak_memory_delta(device: torch.device, baseline: int) -> int:
    if device.type != "cuda":
        return 0
    torch.cuda.synchronize(device)
    return max(0, torch.cuda.max_memory_allocated(device) - baseline)


def _run_cached_once(
    executor: ReferenceExecutor,
    prompt_ids: torch.Tensor,
    output_tokens: int,
    *,
    trusted_decode_tokens: bool,
) -> tuple[float, list[float], float, int]:
    device = prompt_ids.device
    slots = executor.lease_slots(prompt_ids.shape[0])
    baseline_memory = _reset_peak_memory(device)
    try:
        prefill, ttft_ms = _timed_call(
            lambda: executor.prefill(prompt_ids, slots).last_logits.argmax(
                dim=-1,
                keepdim=True,
            ),
            device=device,
        )
        next_token_ids = prefill
        decode_latencies: list[float] = []
        for _ in range(output_tokens - 1):
            next_token_ids, elapsed_ms = _timed_call(
                lambda current_token_ids=next_token_ids: executor.decode(
                    current_token_ids,
                    slots,
                    trusted_token_ids=trusted_decode_tokens,
                ).last_logits.argmax(dim=-1, keepdim=True),
                device=device,
            )
            decode_latencies.append(elapsed_ms)
        generation_ms = ttft_ms + sum(decode_latencies)
        peak_memory = _peak_memory_delta(device, baseline_memory)
        return ttft_ms, decode_latencies, generation_ms, peak_memory
    finally:
        executor.release_slots(slots)


def _run_full_prefix_once(
    executor: ReferenceExecutor,
    prompt_ids: torch.Tensor,
    output_tokens: int,
    *,
    trusted_decode_tokens: bool,
) -> tuple[float, list[float], float, int]:
    del trusted_decode_tokens
    device = prompt_ids.device
    baseline_memory = _reset_peak_memory(device)
    tokens = prompt_ids

    def first_token() -> torch.Tensor:
        return executor.forward_full_prefix(tokens)[:, -1, :].argmax(
            dim=-1,
            keepdim=True,
        )

    next_token_ids, ttft_ms = _timed_call(first_token, device=device)
    decode_latencies: list[float] = []
    for _ in range(output_tokens - 1):
        tokens = torch.cat((tokens, next_token_ids), dim=1)

        def next_token(current_tokens: torch.Tensor = tokens) -> torch.Tensor:
            return executor.forward_full_prefix(current_tokens)[:, -1, :].argmax(
                dim=-1,
                keepdim=True,
            )

        next_token_ids, elapsed_ms = _timed_call(next_token, device=device)
        decode_latencies.append(elapsed_ms)
    generation_ms = ttft_ms + sum(decode_latencies)
    peak_memory = _peak_memory_delta(device, baseline_memory)
    return ttft_ms, decode_latencies, generation_ms, peak_memory


def benchmark_execution(
    executor: ReferenceExecutor,
    prompt_ids: torch.Tensor,
    workload: BenchmarkWorkload,
    *,
    path: Literal["cached", "full_prefix"],
    trusted_decode_tokens: bool = True,
) -> ExecutionBenchmark:
    """Measure one serial request path with warmup and raw sample retention.

    TTFT includes prefill/full-prefix forward plus greedy argmax. TPOT contains
    every later decode iteration. Each reported run generates
    ``batch_size * output_tokens`` tokens.
    """

    workload.validate(executor)
    if path not in {"cached", "full_prefix"}:
        raise ValueError("path must be 'cached' or 'full_prefix'")
    if type(trusted_decode_tokens) is not bool:
        raise TypeError("trusted_decode_tokens must be a bool")
    expected_shape = (workload.batch_size, workload.prompt_length)
    if tuple(prompt_ids.shape) != expected_shape:
        raise ValueError(
            f"prompt_ids must have shape {expected_shape}, got {tuple(prompt_ids.shape)}"
        )
    parameter = next(executor.model.parameters())
    if prompt_ids.device != parameter.device or prompt_ids.dtype != torch.long:
        raise ValueError("prompt_ids must be torch.long on the model device")

    runner = _run_cached_once if path == "cached" else _run_full_prefix_once
    for _ in range(workload.warmup_runs):
        runner(
            executor,
            prompt_ids,
            workload.output_tokens,
            trusted_decode_tokens=trusted_decode_tokens,
        )

    ttft_samples: list[float] = []
    tpot_samples: list[float] = []
    generation_samples: list[float] = []
    throughput_samples: list[float] = []
    peak_memory_samples: list[int] = []
    produced_tokens = workload.batch_size * workload.output_tokens
    for _ in range(workload.measured_runs):
        ttft, decode, generation, peak_memory = runner(
            executor,
            prompt_ids,
            workload.output_tokens,
            trusted_decode_tokens=trusted_decode_tokens,
        )
        ttft_samples.append(ttft)
        tpot_samples.extend(decode)
        generation_samples.append(generation)
        throughput_samples.append(produced_tokens / (generation / 1000.0))
        peak_memory_samples.append(peak_memory)
    return ExecutionBenchmark(
        path=path,
        ttft_ms=tuple(ttft_samples),
        tpot_ms=tuple(tpot_samples),
        generation_ms=tuple(generation_samples),
        tokens_per_second=tuple(throughput_samples),
        peak_transient_memory_bytes=tuple(peak_memory_samples),
    )
