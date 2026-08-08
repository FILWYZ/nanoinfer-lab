"""FCFS request scheduler with explicit token and KV admission budgets."""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum

import torch

from .executor import CachedForwardOutput, ReferenceExecutor


class RequestStatus(str, Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"
    CANCELLED = "cancelled"
    TIMEOUT = "timeout"
    FAILED = "failed"

    @property
    def terminal(self) -> bool:
        return self in {
            RequestStatus.FINISHED,
            RequestStatus.CANCELLED,
            RequestStatus.TIMEOUT,
            RequestStatus.FAILED,
        }


class AdmissionBlockReason(str, Enum):
    NONE = "none"
    BATCH_CAPACITY = "batch_capacity"
    TOKEN_BUDGET = "token_budget"
    KV_CAPACITY = "kv_capacity"


@dataclass(frozen=True)
class SchedulerConfig:
    max_batch_size: int
    max_num_tokens: int

    def validate(self, executor: ReferenceExecutor) -> None:
        for name, value in (
            ("max_batch_size", self.max_batch_size),
            ("max_num_tokens", self.max_num_tokens),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive int")
        if self.max_batch_size > executor.runtime.max_batch_size:
            raise ValueError("scheduler max_batch_size exceeds runtime max_batch_size")


@dataclass
class Request:
    request_id: str
    prompt_token_ids: tuple[int, ...]
    max_new_tokens: int
    status: RequestStatus
    created_at_s: float
    reserved_kv_tokens: int
    slot_id: int | None = None
    scheduled_at_s: float | None = None
    finished_at_s: float | None = None
    terminal_detail: str | None = None

    @property
    def prompt_token_count(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def max_total_tokens(self) -> int:
        return self.prompt_token_count + self.max_new_tokens

    @property
    def queue_latency_s(self) -> float | None:
        if self.scheduled_at_s is None:
            return None
        return self.scheduled_at_s - self.created_at_s


@dataclass(frozen=True)
class SchedulerDecision:
    admitted_request_ids: tuple[str, ...]
    batch_token_count: int
    block_reason: AdmissionBlockReason
    waiting_requests: int
    running_requests: int
    reserved_kv_tokens: int
    free_kv_tokens: int


@dataclass(frozen=True)
class SchedulerSnapshot:
    submitted_requests: int
    waiting_requests: int
    running_requests: int
    finished_requests: int
    cancelled_requests: int
    timeout_requests: int
    failed_requests: int
    reserved_kv_tokens: int
    free_kv_tokens: int
    kv_reservation_utilization: float
    admission_rounds: int
    admitted_requests: int
    queue_latencies_s: tuple[float, ...]


class FCFSScheduler:
    """Strict FCFS admission controller and request lifecycle owner.

    M4 reserves each admitted request's worst-case KV footprint. This is
    deliberately conservative: it guarantees that a request accepted by the
    scheduler can reach ``prompt + max_new_tokens`` without a capacity OOM.
    Dynamic per-iteration reservation belongs to Continuous Batching.
    """

    def __init__(
        self,
        executor: ReferenceExecutor,
        config: SchedulerConfig,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not isinstance(executor, ReferenceExecutor):
            raise TypeError("executor must be a ReferenceExecutor")
        if not isinstance(config, SchedulerConfig):
            raise TypeError("config must be a SchedulerConfig")
        if not callable(clock):
            raise TypeError("clock must be callable")
        config.validate(executor)
        self.executor = executor
        self.config = config
        self._clock = clock
        self._requests: dict[str, Request] = {}
        self._waiting: deque[str] = deque()
        self._running: dict[str, Request] = {}
        self._total_kv_tokens = executor.cache.metrics().total_capacity_tokens
        self._reserved_kv_tokens = 0
        self._admission_rounds = 0
        self._admitted_requests = 0

    @property
    def total_kv_tokens(self) -> int:
        return self._total_kv_tokens

    @property
    def reserved_kv_tokens(self) -> int:
        return self._reserved_kv_tokens

    @property
    def free_kv_tokens(self) -> int:
        return self._total_kv_tokens - self._reserved_kv_tokens

    def submit(
        self,
        request_id: str,
        prompt_token_ids: Sequence[int],
        *,
        max_new_tokens: int,
    ) -> Request:
        if not isinstance(request_id, str) or not request_id.strip():
            raise ValueError("request_id must be a non-empty string")
        if request_id in self._requests:
            raise ValueError(f"duplicate request_id: {request_id!r}")
        if isinstance(prompt_token_ids, (str, bytes)) or not isinstance(
            prompt_token_ids, Sequence
        ):
            raise TypeError("prompt_token_ids must be a sequence of ints")
        prompt = tuple(prompt_token_ids)
        if not prompt:
            raise ValueError("prompt_token_ids must not be empty")
        if any(type(token_id) is not int for token_id in prompt):
            raise TypeError("prompt_token_ids must contain ints")
        vocab_size = self.executor.model.config.vocab_size
        if any(not 0 <= token_id < vocab_size for token_id in prompt):
            raise ValueError("prompt token ids are outside the model vocabulary")
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a non-negative int")
        max_total_tokens = len(prompt) + max_new_tokens
        if max_total_tokens > self.executor.runtime.max_sequence_length:
            raise ValueError(
                "request prompt plus max_new_tokens exceeds runtime capacity"
            )
        if len(prompt) > self.config.max_num_tokens:
            raise ValueError(
                "prompt exceeds max_num_tokens; chunked prefill is not available"
            )
        reservation = self._kv_reservation_for(max_total_tokens)
        if reservation > self._total_kv_tokens:
            raise ValueError("one request exceeds total KV cache capacity")
        request = Request(
            request_id=request_id,
            prompt_token_ids=prompt,
            max_new_tokens=max_new_tokens,
            status=RequestStatus.WAITING,
            created_at_s=float(self._clock()),
            reserved_kv_tokens=reservation,
        )
        self._requests[request_id] = request
        self._waiting.append(request_id)
        return request

    def schedule(self) -> SchedulerDecision:
        admitted: list[str] = []
        admitted_tokens = 0
        block_reason = AdmissionBlockReason.NONE
        self._admission_rounds += 1

        while self._waiting:
            if len(self._running) >= self.config.max_batch_size:
                block_reason = AdmissionBlockReason.BATCH_CAPACITY
                break
            request = self._requests[self._waiting[0]]
            if (
                admitted_tokens + request.prompt_token_count
                > self.config.max_num_tokens
            ):
                block_reason = AdmissionBlockReason.TOKEN_BUDGET
                break
            if request.reserved_kv_tokens > self.free_kv_tokens:
                block_reason = AdmissionBlockReason.KV_CAPACITY
                break

            slot_id = self.executor.lease_slots(1)[0]
            self._waiting.popleft()
            request.slot_id = slot_id
            request.scheduled_at_s = float(self._clock())
            request.status = RequestStatus.RUNNING
            self._running[request.request_id] = request
            self._reserved_kv_tokens += request.reserved_kv_tokens
            self._admitted_requests += 1
            admitted.append(request.request_id)
            admitted_tokens += request.prompt_token_count

        return SchedulerDecision(
            admitted_request_ids=tuple(admitted),
            batch_token_count=admitted_tokens,
            block_reason=block_reason,
            waiting_requests=len(self._waiting),
            running_requests=len(self._running),
            reserved_kv_tokens=self.reserved_kv_tokens,
            free_kv_tokens=self.free_kv_tokens,
        )

    def finish(self, request_id: str, detail: str | None = None) -> Request:
        request = self.get_request(request_id)
        if request.status is not RequestStatus.RUNNING:
            raise RuntimeError("only a RUNNING request can finish")
        return self._terminate(request, RequestStatus.FINISHED, detail)

    def execute_prefill(self, request_id: str) -> CachedForwardOutput:
        """Run one admitted request and fail it atomically on execution errors."""

        request = self._require_running(request_id)
        input_ids = torch.tensor(
            request.prompt_token_ids,
            device=next(self.executor.model.parameters()).device,
            dtype=torch.long,
        ).unsqueeze(0)
        try:
            return self.executor.prefill(input_ids, (request.slot_id,))
        except Exception as error:
            self.fail(request_id, f"prefill failed: {type(error).__name__}: {error}")
            raise

    def execute_decode(
        self,
        request_id: str,
        next_token_id: int,
    ) -> CachedForwardOutput:
        """Run one decode token and release all request resources on failure."""

        request = self._require_running(request_id)
        if type(next_token_id) is not int:
            raise TypeError("next_token_id must be an int")
        input_ids = torch.tensor(
            [[next_token_id]],
            device=next(self.executor.model.parameters()).device,
            dtype=torch.long,
        )
        try:
            return self.executor.decode(
                input_ids,
                (request.slot_id,),
                trusted_token_ids=False,
            )
        except Exception as error:
            self.fail(request_id, f"decode failed: {type(error).__name__}: {error}")
            raise

    def cancel(self, request_id: str, detail: str | None = None) -> Request:
        return self._terminate_nonterminal(
            request_id,
            RequestStatus.CANCELLED,
            detail,
        )

    def timeout(self, request_id: str, detail: str | None = None) -> Request:
        return self._terminate_nonterminal(
            request_id,
            RequestStatus.TIMEOUT,
            detail,
        )

    def fail(self, request_id: str, detail: str | None = None) -> Request:
        return self._terminate_nonterminal(
            request_id,
            RequestStatus.FAILED,
            detail,
        )

    def get_request(self, request_id: str) -> Request:
        try:
            return self._requests[request_id]
        except KeyError as error:
            raise KeyError(f"unknown request_id: {request_id!r}") from error

    def waiting_request_ids(self) -> tuple[str, ...]:
        return tuple(self._waiting)

    def running_request_ids(self) -> tuple[str, ...]:
        return tuple(self._running)

    def snapshot(self) -> SchedulerSnapshot:
        counts = {status: 0 for status in RequestStatus}
        queue_latencies: list[float] = []
        for request in self._requests.values():
            counts[request.status] += 1
            if request.queue_latency_s is not None:
                queue_latencies.append(request.queue_latency_s)
        return SchedulerSnapshot(
            submitted_requests=len(self._requests),
            waiting_requests=counts[RequestStatus.WAITING],
            running_requests=counts[RequestStatus.RUNNING],
            finished_requests=counts[RequestStatus.FINISHED],
            cancelled_requests=counts[RequestStatus.CANCELLED],
            timeout_requests=counts[RequestStatus.TIMEOUT],
            failed_requests=counts[RequestStatus.FAILED],
            reserved_kv_tokens=self.reserved_kv_tokens,
            free_kv_tokens=self.free_kv_tokens,
            kv_reservation_utilization=(self.reserved_kv_tokens / self.total_kv_tokens),
            admission_rounds=self._admission_rounds,
            admitted_requests=self._admitted_requests,
            queue_latencies_s=tuple(queue_latencies),
        )

    def _terminate_nonterminal(
        self,
        request_id: str,
        status: RequestStatus,
        detail: str | None,
    ) -> Request:
        request = self.get_request(request_id)
        if request.status.terminal:
            raise RuntimeError("request is already terminal")
        return self._terminate(request, status, detail)

    def _require_running(self, request_id: str) -> Request:
        request = self.get_request(request_id)
        if request.status is not RequestStatus.RUNNING or request.slot_id is None:
            raise RuntimeError("request must be RUNNING with a cache slot")
        return request

    def _terminate(
        self,
        request: Request,
        status: RequestStatus,
        detail: str | None,
    ) -> Request:
        if not status.terminal:
            raise ValueError("target request status must be terminal")
        if detail is not None and not isinstance(detail, str):
            raise TypeError("terminal detail must be a string or None")
        if request.status is RequestStatus.WAITING:
            self._waiting.remove(request.request_id)
        elif request.status is RequestStatus.RUNNING:
            if request.slot_id is None:
                raise RuntimeError("RUNNING request has no cache slot")
            self.executor.release_slots((request.slot_id,))
            del self._running[request.request_id]
            self._reserved_kv_tokens -= request.reserved_kv_tokens
            request.slot_id = None
        else:
            raise RuntimeError("request is already terminal")
        request.status = status
        request.finished_at_s = float(self._clock())
        request.terminal_detail = detail
        return request

    def _kv_reservation_for(self, max_total_tokens: int) -> int:
        if self.executor.runtime.cache_backend == "paged":
            block_size = self.executor.runtime.kv_block_size
            return math.ceil(max_total_tokens / block_size) * block_size
        return self.executor.runtime.max_sequence_length
