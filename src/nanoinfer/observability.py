"""Prometheus-compatible runtime metrics with request latency timelines."""

from __future__ import annotations

import math
import threading
from collections import deque
from dataclasses import dataclass, field

from .continuous_batching import IterationResult
from .scheduler import RequestStatus

DEFAULT_LATENCY_BUCKETS = (
    0.0005,
    0.001,
    0.002,
    0.005,
    0.01,
    0.02,
    0.05,
    0.1,
    0.2,
    0.5,
    1.0,
    2.0,
    5.0,
    10.0,
    30.0,
    60.0,
)
BATCH_BUCKETS = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)


@dataclass
class Histogram:
    buckets: tuple[float, ...]
    max_samples: int = 100_000
    values: deque[float] = field(init=False)
    _bucket_counts: list[int] = field(init=False)
    _count: int = field(default=0, init=False)
    _total: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        if self.max_samples <= 0:
            raise ValueError("max_samples must be positive")
        if tuple(sorted(self.buckets)) != self.buckets:
            raise ValueError("histogram buckets must be sorted")
        self.values = deque(maxlen=self.max_samples)
        self._bucket_counts = [0] * len(self.buckets)

    def observe(self, value: float) -> None:
        converted = float(value)
        if not math.isfinite(converted) or converted < 0.0:
            raise ValueError("histogram observation must be finite and non-negative")
        self.values.append(converted)
        self._count += 1
        self._total += converted
        for index, boundary in enumerate(self.buckets):
            if converted <= boundary:
                self._bucket_counts[index] += 1

    @property
    def count(self) -> int:
        return self._count

    @property
    def total(self) -> float:
        return self._total

    def percentile(self, fraction: float) -> float | None:
        if not self.values:
            return None
        ordered = sorted(self.values)
        index = max(
            0,
            min(len(ordered) - 1, round((len(ordered) - 1) * fraction)),
        )
        return ordered[index]


@dataclass
class _RequestTimeline:
    created_at_s: float
    first_token_at_s: float | None = None
    last_token_at_s: float | None = None
    terminal_recorded: bool = False


@dataclass(frozen=True)
class ObservabilitySnapshot:
    ttft_s: tuple[float, ...]
    tpot_s: tuple[float, ...]
    e2e_s: tuple[float, ...]
    queue_latency_s: tuple[float, ...]
    prefill_latency_s: tuple[float, ...]
    decode_latency_s: tuple[float, ...]
    batch_sizes: tuple[float, ...]
    input_tokens: int
    output_tokens: int
    iterations: int
    prefill_groups: int
    decode_groups: int


class NanoInferMetrics:
    """In-process registry rendered in Prometheus text exposition format."""

    def __init__(self, *, throughput_window_s: float = 10.0) -> None:
        if throughput_window_s <= 0.0:
            raise ValueError("throughput_window_s must be positive")
        self.throughput_window_s = float(throughput_window_s)
        self._lock = threading.RLock()
        self._timelines: dict[str, _RequestTimeline] = {}
        self._ttft = Histogram(DEFAULT_LATENCY_BUCKETS)
        self._tpot = Histogram(DEFAULT_LATENCY_BUCKETS)
        self._e2e = Histogram(DEFAULT_LATENCY_BUCKETS)
        self._queue = Histogram(DEFAULT_LATENCY_BUCKETS)
        self._prefill = Histogram(DEFAULT_LATENCY_BUCKETS)
        self._decode = Histogram(DEFAULT_LATENCY_BUCKETS)
        self._batch = Histogram(BATCH_BUCKETS)
        self._input_tokens = 0
        self._output_tokens = 0
        self._iterations = 0
        self._prefill_groups = 0
        self._decode_groups = 0
        self._token_timestamps: deque[float] = deque()

    def request_submitted(self, request_id: str, created_at_s: float) -> None:
        with self._lock:
            if request_id in self._timelines:
                raise ValueError(f"duplicate metrics request: {request_id!r}")
            self._timelines[request_id] = _RequestTimeline(float(created_at_s))

    def observe_iteration(
        self,
        result: IterationResult,
        *,
        now_s: float,
    ) -> None:
        with self._lock:
            self._iterations += 1
            self._prefill_groups += len(result.prefill_groups)
            self._decode_groups += len(result.decode_groups)
            self._input_tokens += result.input_tokens
            if result.processed_requests > 0:
                self._batch.observe(float(result.processed_requests))
            for group in result.prefill_groups:
                self._prefill.observe(group.duration_s)
            for group in result.decode_groups:
                self._decode.observe(group.duration_s)
            self._trim_token_window(float(now_s))

    def token_emitted(self, request_id: str, now_s: float) -> None:
        with self._lock:
            timeline = self._timelines[request_id]
            timestamp = float(now_s)
            if timeline.first_token_at_s is None:
                timeline.first_token_at_s = timestamp
                self._ttft.observe(timestamp - timeline.created_at_s)
            elif timeline.last_token_at_s is not None:
                self._tpot.observe(timestamp - timeline.last_token_at_s)
            timeline.last_token_at_s = timestamp
            self._output_tokens += 1
            self._token_timestamps.append(timestamp)
            self._trim_token_window(timestamp)

    def request_terminal(
        self,
        request_id: str,
        status: RequestStatus,
        *,
        now_s: float,
        queue_latency_s: float | None,
    ) -> None:
        del status
        with self._lock:
            timeline = self._timelines.pop(request_id, None)
            if timeline is None or timeline.terminal_recorded:
                return
            timeline.terminal_recorded = True
            self._e2e.observe(float(now_s) - timeline.created_at_s)
            if queue_latency_s is not None:
                self._queue.observe(queue_latency_s)

    def snapshot(self) -> ObservabilitySnapshot:
        with self._lock:
            return ObservabilitySnapshot(
                ttft_s=tuple(self._ttft.values),
                tpot_s=tuple(self._tpot.values),
                e2e_s=tuple(self._e2e.values),
                queue_latency_s=tuple(self._queue.values),
                prefill_latency_s=tuple(self._prefill.values),
                decode_latency_s=tuple(self._decode.values),
                batch_sizes=tuple(self._batch.values),
                input_tokens=self._input_tokens,
                output_tokens=self._output_tokens,
                iterations=self._iterations,
                prefill_groups=self._prefill_groups,
                decode_groups=self._decode_groups,
            )

    def render(self, manager, *, now_s: float) -> str:
        with self._lock:
            self._trim_token_window(float(now_s))
            counters = {
                "nanoinfer_requests_submitted_total": manager.submitted_requests,
                "nanoinfer_requests_completed_total": manager.completed_requests,
                "nanoinfer_requests_failed_total": manager.failed_requests,
                "nanoinfer_requests_cancelled_total": manager.cancelled_requests,
                "nanoinfer_requests_timeout_total": manager.timeout_requests,
                "nanoinfer_requests_rejected_total": manager.rejected_requests,
                "nanoinfer_tokens_input_total": self._input_tokens,
                "nanoinfer_tokens_emitted_total": self._output_tokens,
                "nanoinfer_worker_iterations_total": self._iterations,
                "nanoinfer_cuda_graph_captures_total": manager.graph_captures,
                "nanoinfer_cuda_graph_replays_total": manager.graph_replays,
                "nanoinfer_cuda_graph_fallbacks_total": manager.graph_fallback_calls,
                "nanoinfer_prefix_cache_hits_total": manager.prefix_cache_hits,
                "nanoinfer_prefix_cache_misses_total": manager.prefix_cache_misses,
                "nanoinfer_prefix_cache_evictions_total": manager.prefix_cache_evictions,
                "nanoinfer_prefix_cache_single_hit_rejections_total": (
                    manager.prefix_cache_single_hit_rejections
                ),
            }
            gauges = {
                "nanoinfer_requests_active": manager.active_requests,
                "nanoinfer_waiting_requests": manager.waiting_requests,
                "nanoinfer_running_requests": manager.running_requests,
                "nanoinfer_kv_used_tokens": manager.kv_used_tokens,
                "nanoinfer_kv_capacity_tokens": manager.kv_capacity_tokens,
                "nanoinfer_kv_utilization": manager.kv_utilization,
                "nanoinfer_gpu_memory_allocated_bytes": manager.gpu_memory_allocated_bytes,
                "nanoinfer_gpu_memory_reserved_bytes": manager.gpu_memory_reserved_bytes,
                "nanoinfer_batch_size": manager.current_batch_size,
                "nanoinfer_token_throughput": (
                    len(self._token_timestamps) / self.throughput_window_s
                ),
                "nanoinfer_prefix_cache_entries": manager.prefix_cache_entries,
                "nanoinfer_prefix_cache_cached_tokens": (
                    manager.prefix_cache_cached_tokens
                ),
                "nanoinfer_prefix_cache_tail_bytes": manager.prefix_cache_tail_bytes,
            }
            lines: list[str] = []
            for name, value in counters.items():
                lines.extend((f"# TYPE {name} counter", f"{name} {value}"))
            for name, value in gauges.items():
                lines.extend((f"# TYPE {name} gauge", f"{name} {value}"))
            for name, histogram in (
                ("nanoinfer_ttft_seconds", self._ttft),
                ("nanoinfer_tpot_seconds", self._tpot),
                ("nanoinfer_e2e_latency_seconds", self._e2e),
                ("nanoinfer_queue_latency_seconds", self._queue),
                ("nanoinfer_prefill_latency_seconds", self._prefill),
                ("nanoinfer_decode_latency_seconds", self._decode),
                ("nanoinfer_batch_size_observed", self._batch),
            ):
                lines.extend(self._render_histogram(name, histogram))
            return "\n".join(lines) + "\n"

    def _trim_token_window(self, now_s: float) -> None:
        threshold = now_s - self.throughput_window_s
        while self._token_timestamps and self._token_timestamps[0] < threshold:
            self._token_timestamps.popleft()

    @staticmethod
    def _render_histogram(name: str, histogram: Histogram) -> list[str]:
        lines = [f"# TYPE {name} histogram"]
        for boundary, count in zip(
            histogram.buckets,
            histogram._bucket_counts,
            strict=True,
        ):
            lines.append(f'{name}_bucket{{le="{boundary:g}"}} {count}')
        lines.extend(
            (
                f'{name}_bucket{{le="+Inf"}} {histogram.count}',
                f"{name}_sum {histogram.total}",
                f"{name}_count {histogram.count}",
            )
        )
        return lines
