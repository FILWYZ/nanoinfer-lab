"""Open-loop online serving benchmark contracts and latency aggregation."""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from statistics import fmean
from typing import Protocol


@dataclass(frozen=True)
class BackendGeneration:
    token_timestamps_s: tuple[float, ...]
    finished_at_s: float
    queue_latency_s: float | None = None


class OnlineBackend(Protocol):
    name: str

    async def generate(
        self,
        request_id: str,
        prompt_token_ids: tuple[int, ...],
        max_new_tokens: int,
    ) -> BackendGeneration: ...


@dataclass(frozen=True)
class RequestTrace:
    request_id: str
    prompt_tokens: int
    output_tokens: int
    scheduled_at_s: float
    arrived_at_s: float
    token_timestamps_s: tuple[float, ...]
    finished_at_s: float
    queue_latency_s: float | None
    error: str | None

    @property
    def ttft_s(self) -> float | None:
        if not self.token_timestamps_s:
            return None
        return self.token_timestamps_s[0] - self.arrived_at_s

    @property
    def tpot_s(self) -> tuple[float, ...]:
        return tuple(
            current - previous
            for previous, current in zip(
                self.token_timestamps_s,
                self.token_timestamps_s[1:],
                strict=False,
            )
        )

    @property
    def e2e_s(self) -> float:
        return self.finished_at_s - self.arrived_at_s

    @property
    def arrival_lag_s(self) -> float:
        return self.arrived_at_s - self.scheduled_at_s


@dataclass(frozen=True)
class DistributionSummary:
    count: int
    minimum: float | None
    mean: float | None
    p50: float | None
    p95: float | None
    p99: float | None
    maximum: float | None


@dataclass(frozen=True)
class OnlineBenchmarkResult:
    backend: str
    request_rate: float
    arrival_pattern: str
    requested_requests: int
    completed_requests: int
    failed_requests: int
    prompt_tokens: int
    output_tokens: int
    duration_s: float
    achieved_arrival_rate: float
    request_throughput: float
    token_throughput: float
    arrival_lag_s: DistributionSummary
    ttft_s: DistributionSummary
    tpot_s: DistributionSummary
    e2e_s: DistributionSummary
    queue_latency_s: DistributionSummary
    traces: tuple[RequestTrace, ...]

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["failure_rate"] = self.failed_requests / self.requested_requests
        return result


def percentile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be between zero and one")
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def summarize(values: Sequence[float]) -> DistributionSummary:
    converted = tuple(float(value) for value in values)
    if not converted:
        return DistributionSummary(0, None, None, None, None, None, None)
    return DistributionSummary(
        count=len(converted),
        minimum=min(converted),
        mean=fmean(converted),
        p50=percentile(converted, 0.50),
        p95=percentile(converted, 0.95),
        p99=percentile(converted, 0.99),
        maximum=max(converted),
    )


async def run_open_loop(
    backend: OnlineBackend,
    prompts: Sequence[tuple[int, ...]],
    *,
    request_rate: float,
    num_requests: int,
    max_new_tokens: int,
    clock: Callable[[], float] = time.perf_counter,
) -> OnlineBenchmarkResult:
    """Issue deterministic open-loop arrivals independent of backend completion."""

    if not prompts or any(not prompt for prompt in prompts):
        raise ValueError("prompts must contain non-empty token sequences")
    if (
        isinstance(request_rate, bool)
        or not isinstance(request_rate, (int, float))
        or float(request_rate) <= 0.0
    ):
        raise ValueError("request_rate must be positive")
    for name, value in (
        ("num_requests", num_requests),
        ("max_new_tokens", max_new_tokens),
    ):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive int")

    interval_s = 1.0 / float(request_rate)
    benchmark_started_s = float(clock())

    async def issue(index: int) -> RequestTrace:
        scheduled_at_s = benchmark_started_s + index * interval_s
        await asyncio.sleep(max(0.0, scheduled_at_s - float(clock())))
        arrived_at_s = float(clock())
        request_id = f"online-{index:06d}"
        prompt = tuple(prompts[index % len(prompts)])
        try:
            generation = await backend.generate(
                request_id,
                prompt,
                max_new_tokens,
            )
            return RequestTrace(
                request_id=request_id,
                prompt_tokens=len(prompt),
                output_tokens=len(generation.token_timestamps_s),
                scheduled_at_s=scheduled_at_s,
                arrived_at_s=arrived_at_s,
                token_timestamps_s=generation.token_timestamps_s,
                finished_at_s=generation.finished_at_s,
                queue_latency_s=generation.queue_latency_s,
                error=None,
            )
        except Exception as error:  # noqa: BLE001 - retain every failed arrival
            return RequestTrace(
                request_id=request_id,
                prompt_tokens=len(prompt),
                output_tokens=0,
                scheduled_at_s=scheduled_at_s,
                arrived_at_s=arrived_at_s,
                token_timestamps_s=(),
                finished_at_s=float(clock()),
                queue_latency_s=None,
                error=f"{type(error).__name__}: {error}",
            )

    traces = tuple(
        sorted(
            await asyncio.gather(*(issue(index) for index in range(num_requests))),
            key=lambda trace: trace.request_id,
        )
    )
    completed = tuple(trace for trace in traces if trace.error is None)
    failed_requests = len(traces) - len(completed)
    first_arrival_s = min(trace.arrived_at_s for trace in traces)
    last_arrival_s = max(trace.arrived_at_s for trace in traces)
    finished_at_s = max(trace.finished_at_s for trace in traces)
    duration_s = max(finished_at_s - first_arrival_s, 1e-12)
    arrival_span_s = last_arrival_s - first_arrival_s
    achieved_arrival_rate = (
        (len(traces) - 1) / arrival_span_s
        if len(traces) > 1 and arrival_span_s > 0.0
        else float(request_rate)
    )
    ttft_values = tuple(
        value
        for trace in completed
        if (value := trace.ttft_s) is not None
    )
    tpot_values = tuple(
        value for trace in completed for value in trace.tpot_s
    )
    queue_values = tuple(
        trace.queue_latency_s
        for trace in completed
        if trace.queue_latency_s is not None
    )
    prompt_tokens = sum(trace.prompt_tokens for trace in completed)
    output_tokens = sum(trace.output_tokens for trace in completed)
    return OnlineBenchmarkResult(
        backend=backend.name,
        request_rate=float(request_rate),
        arrival_pattern="deterministic_open_loop",
        requested_requests=len(traces),
        completed_requests=len(completed),
        failed_requests=failed_requests,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        duration_s=duration_s,
        achieved_arrival_rate=achieved_arrival_rate,
        request_throughput=len(completed) / duration_s,
        token_throughput=output_tokens / duration_s,
        arrival_lag_s=summarize(tuple(trace.arrival_lag_s for trace in traces)),
        ttft_s=summarize(ttft_values),
        tpot_s=summarize(tpot_values),
        e2e_s=summarize(tuple(trace.e2e_s for trace in completed)),
        queue_latency_s=summarize(queue_values),
        traces=traces,
    )
