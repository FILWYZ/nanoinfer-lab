"""Async serving control plane decoupled from the synchronous model engine."""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass

from .continuous_batching import ContinuousBatchEngine
from .scheduler import RequestStatus


class ServingRequestError(RuntimeError):
    """Raised when an admitted serving request fails during execution."""


@dataclass(frozen=True)
class RunnerRequestSnapshot:
    request_id: str
    status: RequestStatus
    generated_token_ids: tuple[int, ...]
    finish_reason: str | None
    error_detail: str | None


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


class ModelRunner:
    """Thread-safe ownership boundary around one ContinuousBatchEngine."""

    def __init__(self, engine: ContinuousBatchEngine) -> None:
        if not isinstance(engine, ContinuousBatchEngine):
            raise TypeError("engine must be a ContinuousBatchEngine")
        self.engine = engine
        self._lock = threading.Lock()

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

    def step(self) -> None:
        with self._lock:
            self.engine.step()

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
                    )
                )
            return tuple(results)

    def metrics(self) -> RunnerMetrics:
        with self._lock:
            scheduler = self.engine.scheduler.snapshot()
            cache = self.engine.executor.cache.metrics()
            dispatcher = self.engine.decode_dispatcher
            graph = dispatcher.metrics() if dispatcher is not None else None
            return RunnerMetrics(
                waiting_requests=scheduler.waiting_requests,
                running_requests=scheduler.running_requests,
                kv_used_tokens=cache.used_tokens,
                kv_capacity_tokens=cache.total_capacity_tokens,
                kv_utilization=cache.utilization,
                graph_captures=graph.captures if graph is not None else 0,
                graph_replays=graph.replays if graph is not None else 0,
                graph_fallback_calls=graph.fallback_calls if graph is not None else 0,
            )


class RequestHandle:
    """One completion future plus an ordered token event stream."""

    def __init__(
        self,
        request_id: str,
        prompt_token_ids: tuple[int, ...],
        created_at_s: float,
    ) -> None:
        self.request_id = request_id
        self.prompt_token_ids = prompt_token_ids
        self.created_at_s = created_at_s
        self._events: asyncio.Queue[StreamEvent] = asyncio.Queue()
        self._result: asyncio.Future[CompletionResult] = (
            asyncio.get_running_loop().create_future()
        )
        self._emitted_tokens = 0

    async def result(self) -> CompletionResult:
        return await asyncio.shield(self._result)

    async def events(self) -> AsyncIterator[StreamEvent]:
        while True:
            event = await self._events.get()
            yield event
            if event.terminal:
                return


class AsyncRequestManager:
    """Drive dynamic batching in one background worker and publish results."""

    def __init__(
        self,
        runner: ModelRunner,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if not isinstance(runner, ModelRunner):
            raise TypeError("runner must be a ModelRunner")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self.runner = runner
        self._clock = clock
        self._handles: dict[str, RequestHandle] = {}
        self._wake = asyncio.Event()
        self._worker: asyncio.Task[None] | None = None
        self._stopping = False
        self._submitted_requests = 0
        self._completed_requests = 0
        self._failed_requests = 0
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
            await worker
        self._worker = None

    async def submit(
        self,
        prompt_token_ids: tuple[int, ...],
        *,
        max_new_tokens: int,
        eos_token_ids: tuple[int, ...] = (),
        request_id: str | None = None,
    ) -> RequestHandle:
        if self._worker is None or self._stopping:
            raise RuntimeError("request manager is not running")
        identifier = request_id or f"cmpl-{uuid.uuid4().hex}"
        if identifier in self._handles:
            raise ValueError(f"duplicate serving request id: {identifier!r}")
        prompt = tuple(prompt_token_ids)
        created_at_s = float(self._clock())
        handle = RequestHandle(identifier, prompt, created_at_s)
        await asyncio.to_thread(
            self.runner.submit,
            identifier,
            prompt,
            max_new_tokens=max_new_tokens,
            eos_token_ids=tuple(eos_token_ids),
        )
        self._handles[identifier] = handle
        self._submitted_requests += 1
        self._wake.set()
        return handle

    def snapshot(self) -> RequestManagerSnapshot:
        active = self._submitted_requests - self._completed_requests - self._failed_requests
        runtime = self.runner.metrics()
        return RequestManagerSnapshot(
            submitted_requests=self._submitted_requests,
            completed_requests=self._completed_requests,
            failed_requests=self._failed_requests,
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
        )

    async def _worker_loop(self) -> None:
        while True:
            await self._wake.wait()
            self._wake.clear()
            if self._stopping:
                return
            while await asyncio.to_thread(self.runner.has_work):
                await asyncio.to_thread(self.runner.step)
                self._worker_iterations += 1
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
            if not snapshot.status.terminal:
                continue
            finished_at_s = float(self._clock())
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
