"""Async serving control plane decoupled from the synchronous model engine."""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass

import torch

from .continuous_batching import ContinuousBatchEngine, IterationResult
from .observability import NanoInferMetrics
from .scheduler import RequestStatus


class ServingRequestError(RuntimeError):
    """Raised when an admitted serving request fails during execution."""


class RequestQueueFullError(ServingRequestError):
    """Raised when serving backpressure rejects a new request."""


class RequestCancelledError(ServingRequestError):
    """Raised when a request is cancelled before normal completion."""


class RequestTimeoutError(ServingRequestError):
    """Raised when a request exceeds its serving deadline."""


@dataclass(frozen=True)
class RequestManagerConfig:
    max_queue_size: int = 128
    default_timeout_s: float | None = 60.0
    shutdown_grace_s: float = 30.0

    def validate(self) -> None:
        if type(self.max_queue_size) is not int or self.max_queue_size <= 0:
            raise ValueError("max_queue_size must be a positive int")
        for name, value in (
            ("default_timeout_s", self.default_timeout_s),
            ("shutdown_grace_s", self.shutdown_grace_s),
        ):
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or float(value) <= 0.0
            ):
                raise ValueError(f"{name} must be positive or None")


@dataclass(frozen=True)
class RunnerRequestSnapshot:
    request_id: str
    status: RequestStatus
    generated_token_ids: tuple[int, ...]
    finish_reason: str | None
    error_detail: str | None
    queue_latency_s: float | None


@dataclass(frozen=True)
class CompletionResult:
    request_id: str
    prompt_token_ids: tuple[int, ...]
    generated_token_ids: tuple[int, ...]
    finish_reason: str
    created_at_s: float
    finished_at_s: float


@dataclass(frozen=True)
class StreamEvent:
    request_id: str
    token_id: int | None
    finish_reason: str | None
    error_detail: str | None = None

    @property
    def terminal(self) -> bool:
        return self.finish_reason is not None or self.error_detail is not None


@dataclass(frozen=True)
class RequestManagerSnapshot:
    submitted_requests: int
    completed_requests: int
    failed_requests: int
    cancelled_requests: int
    timeout_requests: int
    rejected_requests: int
    active_requests: int
    emitted_tokens: int
    worker_iterations: int
    waiting_requests: int
    running_requests: int
    kv_used_tokens: int
    kv_capacity_tokens: int
    kv_utilization: float
    graph_captures: int
    graph_replays: int
    graph_fallback_calls: int
    gpu_memory_allocated_bytes: int
    gpu_memory_reserved_bytes: int
    current_batch_size: int
    prefix_cache_entries: int
    prefix_cache_cached_tokens: int
    prefix_cache_hits: int
    prefix_cache_misses: int
    prefix_cache_evictions: int
    prefix_cache_tail_bytes: int
    prefix_cache_single_hit_rejections: int


@dataclass(frozen=True)
class RunnerMetrics:
    waiting_requests: int
    running_requests: int
    kv_used_tokens: int
    kv_capacity_tokens: int
    kv_utilization: float
    graph_captures: int
    graph_replays: int
    graph_fallback_calls: int
    gpu_memory_allocated_bytes: int
    gpu_memory_reserved_bytes: int
    current_batch_size: int
    prefix_cache_entries: int
    prefix_cache_cached_tokens: int
    prefix_cache_hits: int
    prefix_cache_misses: int
    prefix_cache_evictions: int
    prefix_cache_tail_bytes: int
    prefix_cache_single_hit_rejections: int


class ModelRunner:
    """Thread-safe ownership boundary around one ContinuousBatchEngine."""

    def __init__(self, engine: ContinuousBatchEngine) -> None:
        if not isinstance(engine, ContinuousBatchEngine):
            raise TypeError("engine must be a ContinuousBatchEngine")
        self.engine = engine
        self._lock = threading.Lock()
        self._last_batch_size = 0

    def submit(
        self,
        request_id: str,
        prompt_token_ids: tuple[int, ...],
        *,
        max_new_tokens: int,
        eos_token_ids: tuple[int, ...],
    ) -> None:
        with self._lock:
            self.engine.submit(
                request_id,
                prompt_token_ids,
                max_new_tokens=max_new_tokens,
                eos_token_ids=eos_token_ids,
            )

    def has_work(self) -> bool:
        with self._lock:
            scheduler = self.engine.scheduler
            return bool(
                scheduler.waiting_request_ids() or scheduler.running_request_ids()
            )

    def step(self) -> IterationResult:
        with self._lock:
            result = self.engine.step()
            self._last_batch_size = result.processed_requests
            return result

    def cancel(self, request_id: str, detail: str) -> bool:
        with self._lock:
            request = self.engine.scheduler.get_request(request_id)
            if request.status.terminal:
                return False
            self.engine.scheduler.cancel(request_id, detail)
            state = self.engine.request_state(request_id)
            state.finish_reason = "cancelled"
            state.error_detail = detail
            return True

    def timeout(self, request_id: str, detail: str) -> bool:
        with self._lock:
            request = self.engine.scheduler.get_request(request_id)
            if request.status.terminal:
                return False
            self.engine.scheduler.timeout(request_id, detail)
            state = self.engine.request_state(request_id)
            state.finish_reason = "timeout"
            state.error_detail = detail
            return True

    def snapshots(
        self, request_ids: tuple[str, ...]
    ) -> tuple[RunnerRequestSnapshot, ...]:
        with self._lock:
            results: list[RunnerRequestSnapshot] = []
            for request_id in request_ids:
                state = self.engine.request_state(request_id)
                request = self.engine.scheduler.get_request(request_id)
                results.append(
                    RunnerRequestSnapshot(
                        request_id=request_id,
                        status=request.status,
                        generated_token_ids=tuple(state.generated_token_ids),
                        finish_reason=state.finish_reason,
                        error_detail=state.error_detail,
                        queue_latency_s=request.queue_latency_s,
                    )
                )
            return tuple(results)

    def metrics(self) -> RunnerMetrics:
        with self._lock:
            scheduler = self.engine.scheduler.snapshot()
            cache = self.engine.executor.cache.metrics()
            dispatcher = self.engine.decode_dispatcher
            graph = dispatcher.metrics() if dispatcher is not None else None
            prefix = (
                self.engine.prefix_cache.metrics()
                if self.engine.prefix_cache is not None
                else None
            )
            parameter = next(self.engine.executor.model.parameters())
            if parameter.device.type == "cuda":
                allocated = torch.cuda.memory_allocated(parameter.device)
                reserved = torch.cuda.memory_reserved(parameter.device)
            else:
                allocated = 0
                reserved = 0
            return RunnerMetrics(
                waiting_requests=scheduler.waiting_requests,
                running_requests=scheduler.running_requests,
                kv_used_tokens=cache.used_tokens,
                kv_capacity_tokens=cache.total_capacity_tokens,
                kv_utilization=cache.utilization,
                graph_captures=graph.captures if graph is not None else 0,
                graph_replays=graph.replays if graph is not None else 0,
                graph_fallback_calls=graph.fallback_calls if graph is not None else 0,
                gpu_memory_allocated_bytes=allocated,
                gpu_memory_reserved_bytes=reserved,
                current_batch_size=self._last_batch_size,
                prefix_cache_entries=prefix.entries if prefix is not None else 0,
                prefix_cache_cached_tokens=(
                    prefix.cached_tokens if prefix is not None else 0
                ),
                prefix_cache_hits=prefix.hits if prefix is not None else 0,
                prefix_cache_misses=prefix.misses if prefix is not None else 0,
                prefix_cache_evictions=prefix.evictions if prefix is not None else 0,
                prefix_cache_tail_bytes=(
                    prefix.tail_physical_bytes if prefix is not None else 0
                ),
                prefix_cache_single_hit_rejections=(
                    prefix.single_hit_rejections if prefix is not None else 0
                ),
            )

    def clear_prefix_cache(self) -> None:
        with self._lock:
            if self.engine.prefix_cache is not None:
                self.engine.prefix_cache.clear()


class RequestHandle:
    """One completion future plus an ordered token event stream."""

    def __init__(
        self,
        request_id: str,
        prompt_token_ids: tuple[int, ...],
        created_at_s: float,
        deadline_s: float | None,
    ) -> None:
        self.request_id = request_id
        self.prompt_token_ids = prompt_token_ids
        self.created_at_s = created_at_s
        self.deadline_s = deadline_s
        self._events: asyncio.Queue[StreamEvent] = asyncio.Queue()
        self._result: asyncio.Future[CompletionResult] = (
            asyncio.get_running_loop().create_future()
        )
        self._result.add_done_callback(self._consume_unobserved_exception)
        self._emitted_tokens = 0

    async def result(self) -> CompletionResult:
        return await asyncio.shield(self._result)

    async def events(self) -> AsyncIterator[StreamEvent]:
        while True:
            event = await self._events.get()
            yield event
            if event.terminal:
                return

    @property
    def done(self) -> bool:
        return self._result.done()

    @staticmethod
    def _consume_unobserved_exception(
        future: asyncio.Future[CompletionResult],
    ) -> None:
        if not future.cancelled():
            future.exception()


class AsyncRequestManager:
    """Drive dynamic batching in one background worker and publish results."""

    def __init__(
        self,
        runner: ModelRunner,
        *,
        config: RequestManagerConfig | None = None,
        metrics: NanoInferMetrics | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if not isinstance(runner, ModelRunner):
            raise TypeError("runner must be a ModelRunner")
        if not callable(clock):
            raise TypeError("clock must be callable")
        if config is None:
            config = RequestManagerConfig()
        if not isinstance(config, RequestManagerConfig):
            raise TypeError("config must be a RequestManagerConfig")
        config.validate()
        self.runner = runner
        self.config = config
        self.metrics = metrics or NanoInferMetrics()
        self._clock = clock
        self._handles: dict[str, RequestHandle] = {}
        self._wake = asyncio.Event()
        self._worker: asyncio.Task[None] | None = None
        self._stopping = False
        self._admission_lock = asyncio.Lock()
        self._submitted_requests = 0
        self._completed_requests = 0
        self._failed_requests = 0
        self._cancelled_requests = 0
        self._timeout_requests = 0
        self._rejected_requests = 0
        self._emitted_tokens = 0
        self._worker_iterations = 0

    async def start(self) -> None:
        if self._worker is not None:
            return
        self._stopping = False
        self._worker = asyncio.create_task(
            self._worker_loop(),
            name="nanoinfer-request-manager",
        )

    @property
    def running(self) -> bool:
        return self._worker is not None and not self._stopping

    async def shutdown(self) -> None:
        self._stopping = True
        self._wake.set()
        worker = self._worker
        if worker is not None:
            try:
                await asyncio.wait_for(
                    asyncio.shield(worker),
                    timeout=float(self.config.shutdown_grace_s),
                )
            except TimeoutError:
                await self._cancel_all("server shutdown grace period expired")
                self._wake.set()
                await worker
        self._worker = None
        await asyncio.to_thread(self.runner.clear_prefix_cache)

    async def submit(
        self,
        prompt_token_ids: tuple[int, ...],
        *,
        max_new_tokens: int,
        eos_token_ids: tuple[int, ...] = (),
        request_id: str | None = None,
        timeout_s: float | None = None,
    ) -> RequestHandle:
        if self._worker is None or self._stopping:
            raise RuntimeError("request manager is not running")
        effective_timeout = (
            self.config.default_timeout_s if timeout_s is None else timeout_s
        )
        if effective_timeout is not None and (
            isinstance(effective_timeout, bool)
            or not isinstance(effective_timeout, (int, float))
            or float(effective_timeout) <= 0.0
        ):
            raise ValueError("timeout_s must be positive or None")
        async with self._admission_lock:
            active = sum(not handle.done for handle in self._handles.values())
            if active >= self.config.max_queue_size:
                self._rejected_requests += 1
                raise RequestQueueFullError(
                    f"request queue is full: limit={self.config.max_queue_size}"
                )
            identifier = request_id or f"cmpl-{uuid.uuid4().hex}"
            if identifier in self._handles:
                raise ValueError(f"duplicate serving request id: {identifier!r}")
            prompt = tuple(prompt_token_ids)
            created_at_s = float(self._clock())
            deadline_s = (
                None
                if effective_timeout is None
                else created_at_s + float(effective_timeout)
            )
            handle = RequestHandle(identifier, prompt, created_at_s, deadline_s)
            await asyncio.to_thread(
                self.runner.submit,
                identifier,
                prompt,
                max_new_tokens=max_new_tokens,
                eos_token_ids=tuple(eos_token_ids),
            )
            self._handles[identifier] = handle
            self._submitted_requests += 1
            self.metrics.request_submitted(identifier, created_at_s)
        self._wake.set()
        return handle

    async def cancel(self, request_id: str, detail: str = "request cancelled") -> bool:
        handle = self._handles.get(request_id)
        if handle is None:
            raise KeyError(f"unknown serving request: {request_id!r}")
        if handle.done:
            return False
        cancelled = await asyncio.to_thread(self.runner.cancel, request_id, detail)
        await self._publish_updates()
        self._wake.set()
        return cancelled

    def snapshot(self) -> RequestManagerSnapshot:
        active = sum(not handle.done for handle in self._handles.values())
        runtime = self.runner.metrics()
        return RequestManagerSnapshot(
            submitted_requests=self._submitted_requests,
            completed_requests=self._completed_requests,
            failed_requests=self._failed_requests,
            cancelled_requests=self._cancelled_requests,
            timeout_requests=self._timeout_requests,
            rejected_requests=self._rejected_requests,
            active_requests=active,
            emitted_tokens=self._emitted_tokens,
            worker_iterations=self._worker_iterations,
            waiting_requests=runtime.waiting_requests,
            running_requests=runtime.running_requests,
            kv_used_tokens=runtime.kv_used_tokens,
            kv_capacity_tokens=runtime.kv_capacity_tokens,
            kv_utilization=runtime.kv_utilization,
            graph_captures=runtime.graph_captures,
            graph_replays=runtime.graph_replays,
            graph_fallback_calls=runtime.graph_fallback_calls,
            gpu_memory_allocated_bytes=runtime.gpu_memory_allocated_bytes,
            gpu_memory_reserved_bytes=runtime.gpu_memory_reserved_bytes,
            current_batch_size=runtime.current_batch_size,
            prefix_cache_entries=runtime.prefix_cache_entries,
            prefix_cache_cached_tokens=runtime.prefix_cache_cached_tokens,
            prefix_cache_hits=runtime.prefix_cache_hits,
            prefix_cache_misses=runtime.prefix_cache_misses,
            prefix_cache_evictions=runtime.prefix_cache_evictions,
            prefix_cache_tail_bytes=runtime.prefix_cache_tail_bytes,
            prefix_cache_single_hit_rejections=(
                runtime.prefix_cache_single_hit_rejections
            ),
        )

    def render_metrics(self) -> str:
        return self.metrics.render(
            self.snapshot(),
            now_s=float(self._clock()),
        )

    async def _worker_loop(self) -> None:
        while True:
            await self._wake.wait()
            self._wake.clear()
            while await asyncio.to_thread(self.runner.has_work):
                await self._expire_requests()
                if not await asyncio.to_thread(self.runner.has_work):
                    break
                result = await asyncio.to_thread(self.runner.step)
                self._worker_iterations += 1
                self.metrics.observe_iteration(
                    result,
                    now_s=float(self._clock()),
                )
                await self._publish_updates()
                await self._expire_requests()
            if self._stopping:
                return

    async def _expire_requests(self) -> None:
        now = float(self._clock())
        expired = tuple(
            request_id
            for request_id, handle in self._handles.items()
            if not handle.done
            and handle.deadline_s is not None
            and now >= handle.deadline_s
        )
        for request_id in expired:
            await asyncio.to_thread(
                self.runner.timeout,
                request_id,
                "request deadline exceeded",
            )
        if expired:
            await self._publish_updates()

    async def _cancel_all(self, detail: str) -> None:
        request_ids = tuple(
            request_id
            for request_id, handle in self._handles.items()
            if not handle.done
        )
        for request_id in request_ids:
            await asyncio.to_thread(self.runner.cancel, request_id, detail)
        if request_ids:
            await self._publish_updates()

    async def _publish_updates(self) -> None:
        active_ids = tuple(
            request_id
            for request_id, handle in self._handles.items()
            if not handle._result.done()
        )
        if not active_ids:
            return
        snapshots = await asyncio.to_thread(self.runner.snapshots, active_ids)
        for snapshot in snapshots:
            handle = self._handles[snapshot.request_id]
            new_tokens = snapshot.generated_token_ids[handle._emitted_tokens :]
            for token_id in new_tokens:
                await handle._events.put(
                    StreamEvent(
                        request_id=snapshot.request_id,
                        token_id=token_id,
                        finish_reason=None,
                    )
                )
                handle._emitted_tokens += 1
                self._emitted_tokens += 1
                self.metrics.token_emitted(
                    snapshot.request_id,
                    float(self._clock()),
                )
            if not snapshot.status.terminal:
                continue
            finished_at_s = float(self._clock())
            self.metrics.request_terminal(
                snapshot.request_id,
                snapshot.status,
                now_s=finished_at_s,
                queue_latency_s=snapshot.queue_latency_s,
            )
            if snapshot.status is RequestStatus.FINISHED:
                finish_reason = snapshot.finish_reason or "length"
                result = CompletionResult(
                    request_id=snapshot.request_id,
                    prompt_token_ids=handle.prompt_token_ids,
                    generated_token_ids=snapshot.generated_token_ids,
                    finish_reason=finish_reason,
                    created_at_s=handle.created_at_s,
                    finished_at_s=finished_at_s,
                )
                handle._result.set_result(result)
                await handle._events.put(
                    StreamEvent(
                        request_id=snapshot.request_id,
                        token_id=None,
                        finish_reason=finish_reason,
                    )
                )
                self._completed_requests += 1
            elif snapshot.status is RequestStatus.CANCELLED:
                detail = snapshot.error_detail or "request cancelled"
                handle._result.set_exception(RequestCancelledError(detail))
                await handle._events.put(
                    StreamEvent(
                        request_id=snapshot.request_id,
                        token_id=None,
                        finish_reason=None,
                        error_detail=detail,
                    )
                )
                self._cancelled_requests += 1
            elif snapshot.status is RequestStatus.TIMEOUT:
                detail = snapshot.error_detail or "request deadline exceeded"
                handle._result.set_exception(RequestTimeoutError(detail))
                await handle._events.put(
                    StreamEvent(
                        request_id=snapshot.request_id,
                        token_id=None,
                        finish_reason=None,
                        error_detail=detail,
                    )
                )
                self._timeout_requests += 1
            else:
                detail = snapshot.error_detail or snapshot.status.value
                error = ServingRequestError(detail)
                handle._result.set_exception(error)
                await handle._events.put(
                    StreamEvent(
                        request_id=snapshot.request_id,
                        token_id=None,
                        finish_reason=None,
                        error_detail=detail,
                    )
                )
                self._failed_requests += 1
