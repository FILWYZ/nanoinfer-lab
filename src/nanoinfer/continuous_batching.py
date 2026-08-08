"""Iteration-level grouped Continuous Batching engine."""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import torch

from .cuda_graph import CUDAGraphDecodeDispatcher
from .paged_cache import ExactPrefixCache, PagedKVCacheStorage
from .scheduler import FCFSScheduler, Request, RequestStatus, SchedulerDecision


@dataclass
class EngineRequestState:
    request_id: str
    eos_token_ids: tuple[int, ...]
    generated_token_ids: list[int] = field(default_factory=list)
    prefilled: bool = False
    finish_reason: str | None = None
    error_detail: str | None = None

    @property
    def output_token_count(self) -> int:
        return len(self.generated_token_ids)


@dataclass(frozen=True)
class ExecutionGroup:
    phase: str
    request_ids: tuple[str, ...]
    input_token_count: int
    cache_length_before: int
    duration_s: float
    cache_lengths_before: tuple[int, ...] = ()

    @property
    def batch_size(self) -> int:
        return len(self.request_ids)


@dataclass(frozen=True)
class IterationResult:
    iteration: int
    admission: SchedulerDecision
    prefill_groups: tuple[ExecutionGroup, ...]
    decode_groups: tuple[ExecutionGroup, ...]
    finished_request_ids: tuple[str, ...]
    failed_request_ids: tuple[str, ...]
    running_request_ids: tuple[str, ...]
    waiting_request_ids: tuple[str, ...]
    processed_requests: int
    input_tokens: int
    output_tokens: int
    duration_s: float


@dataclass(frozen=True)
class EngineSnapshot:
    iterations: int
    submitted_requests: int
    waiting_requests: int
    running_requests: int
    finished_requests: int
    failed_requests: int
    total_output_tokens: int
    total_processed_requests: int
    max_iteration_batch_size: int
    mean_iteration_batch_size: float


class ContinuousBatchEngine:
    """Dynamically regroup Prefill and Decode work every iteration.

    Requests with the same phase and logical cache length execute as a real
    tensor batch. Different lengths coexist in RUNNING state and are emitted
    as separate execution groups until a ragged Paged Attention path exists.
    """

    def __init__(
        self,
        scheduler: FCFSScheduler,
        *,
        decode_dispatcher: CUDAGraphDecodeDispatcher | None = None,
        decode_grouping: str = "context_bucket",
        max_context_waste_ratio: float = 1.5,
        prefill_last_token_only: bool = True,
        prefill_chunk_size: int | None = None,
        prefix_cache_capacity_tokens: int = 0,
        greedy_argmax_in_graph: bool = False,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if not isinstance(scheduler, FCFSScheduler):
            raise TypeError("scheduler must be an FCFSScheduler")
        if not callable(clock):
            raise TypeError("clock must be callable")
        if decode_grouping not in {"exact", "context_bucket", "adaptive"}:
            raise ValueError(
                "decode_grouping must be exact, context_bucket, or adaptive"
            )
        if max_context_waste_ratio < 1.0:
            raise ValueError("max_context_waste_ratio must be at least 1.0")
        if type(prefill_last_token_only) is not bool:
            raise TypeError("prefill_last_token_only must be a bool")
        if prefill_chunk_size is not None and (
            type(prefill_chunk_size) is not int or prefill_chunk_size <= 0
        ):
            raise ValueError("prefill_chunk_size must be a positive int or None")
        if type(prefix_cache_capacity_tokens) is not int or prefix_cache_capacity_tokens < 0:
            raise ValueError("prefix_cache_capacity_tokens must be a non-negative int")
        if prefix_cache_capacity_tokens and not isinstance(
            scheduler.executor.cache, PagedKVCacheStorage
        ):
            raise ValueError("prefix cache requires the paged KV backend")
        if type(greedy_argmax_in_graph) is not bool:
            raise TypeError("greedy_argmax_in_graph must be a bool")
        if decode_dispatcher is not None and (
            not isinstance(decode_dispatcher, CUDAGraphDecodeDispatcher)
            or decode_dispatcher.executor is not scheduler.executor
        ):
            raise ValueError(
                "decode_dispatcher must use the scheduler's ReferenceExecutor"
            )
        self.scheduler = scheduler
        self.executor = scheduler.executor
        self.decode_dispatcher = decode_dispatcher
        self.decode_grouping = decode_grouping
        self.max_context_waste_ratio = float(max_context_waste_ratio)
        self.prefill_last_token_only = prefill_last_token_only
        self.prefill_chunk_size = prefill_chunk_size
        self.prefix_cache = (
            ExactPrefixCache(scheduler.executor.cache, prefix_cache_capacity_tokens)
            if prefix_cache_capacity_tokens
            else None
        )
        self.greedy_argmax_in_graph = greedy_argmax_in_graph
        self._clock = clock
        self._states: dict[str, EngineRequestState] = {}
        self._iteration = 0
        self._iteration_batch_sizes: list[int] = []
        self._total_output_tokens = 0
        self._total_processed_requests = 0

    def submit(
        self,
        request_id: str,
        prompt_token_ids: Sequence[int],
        *,
        max_new_tokens: int,
        eos_token_ids: Sequence[int] = (),
    ) -> Request:
        if isinstance(eos_token_ids, (str, bytes)) or not isinstance(
            eos_token_ids, Sequence
        ):
            raise TypeError("eos_token_ids must be a sequence of ints")
        normalized_eos = tuple(eos_token_ids)
        if any(type(token_id) is not int for token_id in normalized_eos):
            raise TypeError("eos_token_ids must contain ints")
        if len(set(normalized_eos)) != len(normalized_eos):
            raise ValueError("eos_token_ids must be unique")
        vocab_size = self.executor.model.config.vocab_size
        if any(not 0 <= token_id < vocab_size for token_id in normalized_eos):
            raise ValueError("eos_token_ids are outside the model vocabulary")
        request = self.scheduler.submit(
            request_id,
            prompt_token_ids,
            max_new_tokens=max_new_tokens,
        )
        self._states[request_id] = EngineRequestState(
            request_id=request_id,
            eos_token_ids=normalized_eos,
        )
        return request

    def step(self) -> IterationResult:
        started_at = float(self._clock())
        self._iteration += 1
        admission = self.scheduler.schedule()
        finished: list[str] = []
        failed: list[str] = []
        prefill_groups: list[ExecutionGroup] = []
        decode_groups: list[ExecutionGroup] = []
        output_tokens = 0
        input_tokens = 0
        processed_requests = 0

        for request_id in admission.admitted_request_ids:
            request = self.scheduler.get_request(request_id)
            if request.max_new_tokens == 0:
                self.scheduler.finish(request_id, "max_new_tokens=0")
                self._states[request_id].finish_reason = "length"
                finished.append(request_id)

        decode_candidates: list[tuple[str, int, int | None]] = []
        prefill_candidates: list[tuple[str, int, int]] = []
        for request_id in self.scheduler.running_request_ids():
            state = self._states[request_id]
            request = self.scheduler.get_request(request_id)
            if request.slot_id is None:
                raise RuntimeError("RUNNING request has no cache slot")
            length = self.executor.cache.snapshot((request.slot_id,)).lengths[0]
            if not state.prefilled:
                remaining = request.prompt_token_count - length
                if remaining <= 0:
                    raise RuntimeError("unfinished Prefill has no prompt tokens remaining")
                chunk_length = (
                    remaining
                    if self.prefill_chunk_size is None
                    else min(remaining, self.prefill_chunk_size)
                )
                prefill_candidates.append((request_id, length, chunk_length))
                continue
            context_bucket = (
                self.decode_dispatcher.context_bucket_for(length + 1)
                if self.decode_dispatcher is not None
                else None
            )
            decode_candidates.append((request_id, length, context_bucket))

        decode_by_length = self._group_decode_candidates(decode_candidates)

        max_decode_batch = (
            max(self.decode_dispatcher.batch_buckets)
            if self.decode_dispatcher is not None
            else self.executor.runtime.max_batch_size
        )
        for grouped_requests in decode_by_length.values():
            for offset in range(0, len(grouped_requests), max_decode_batch):
                chunk = grouped_requests[offset : offset + max_decode_batch]
                group = tuple(request_id for request_id, _ in chunk)
                cache_lengths = tuple(length for _, length in chunk)
                group_started_at = float(self._clock())
                generated = self._execute_decode_group(group, finished, failed)
                decode_groups.append(
                    ExecutionGroup(
                        phase="decode",
                        request_ids=group,
                        input_token_count=len(group),
                        cache_length_before=max(cache_lengths),
                        duration_s=float(self._clock()) - group_started_at,
                        cache_lengths_before=cache_lengths,
                    )
                )
                input_tokens += len(group)
                processed_requests += len(group)
                output_tokens += generated

        prefill_groups_by_shape: dict[tuple[int, int], list[str]] = defaultdict(list)
        for request_id, start, chunk_length in prefill_candidates:
            if start == 0 and self.prefix_cache is not None:
                request = self.scheduler.get_request(request_id)
                if request.slot_id is None:
                    raise RuntimeError("RUNNING request has no cache slot")
                group_started_at = float(self._clock())
                try:
                    entry = self.prefix_cache.restore(
                        request.prompt_token_ids,
                        request.slot_id,
                    )
                except Exception as error:  # noqa: BLE001
                    self._fail_group((request_id,), "prefix restore", error, failed)
                    continue
                if entry is not None:
                    self._states[request_id].prefilled = True
                    self._record_output(request_id, entry.next_token_id, finished)
                    duration = float(self._clock()) - group_started_at
                    prefill_groups.append(
                        ExecutionGroup(
                            phase="prefix_cache",
                            request_ids=(request_id,),
                            input_token_count=request.prompt_token_count,
                            cache_length_before=0,
                            duration_s=duration,
                            cache_lengths_before=(0,),
                        )
                    )
                    input_tokens += request.prompt_token_count
                    processed_requests += 1
                    output_tokens += 1
                    continue
            prefill_groups_by_shape[(start, chunk_length)].append(request_id)

        for (start, chunk_length), request_ids in prefill_groups_by_shape.items():
            group = tuple(request_ids)
            group_started_at = float(self._clock())
            generated = self._execute_prefill_group(
                group,
                start=start,
                chunk_length=chunk_length,
                finished=finished,
                failed=failed,
            )
            prefill_groups.append(
                ExecutionGroup(
                    phase="prefill",
                    request_ids=group,
                    input_token_count=len(group) * chunk_length,
                    cache_length_before=start,
                    duration_s=float(self._clock()) - group_started_at,
                    cache_lengths_before=(start,) * len(group),
                )
            )
            input_tokens += len(group) * chunk_length
            processed_requests += len(group)
            output_tokens += generated

        duration_s = float(self._clock()) - started_at
        self._iteration_batch_sizes.append(processed_requests)
        self._total_processed_requests += processed_requests
        self._total_output_tokens += output_tokens
        return IterationResult(
            iteration=self._iteration,
            admission=admission,
            prefill_groups=tuple(prefill_groups),
            decode_groups=tuple(decode_groups),
            finished_request_ids=tuple(finished),
            failed_request_ids=tuple(failed),
            running_request_ids=self.scheduler.running_request_ids(),
            waiting_request_ids=self.scheduler.waiting_request_ids(),
            processed_requests=processed_requests,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            duration_s=duration_s,
        )

    def _group_decode_candidates(
        self,
        candidates: list[tuple[str, int, int | None]],
    ) -> dict[int, list[tuple[str, int]]]:
        grouped: dict[int, list[tuple[str, int]]] = defaultdict(list)
        if self.decode_grouping == "exact" or self.decode_dispatcher is None:
            for request_id, length, _ in candidates:
                grouped[length].append((request_id, length))
            return grouped

        supported = [item for item in candidates if item[2] is not None]
        merge_supported = False
        merged_bucket = 0
        if self.decode_grouping == "adaptive" and supported:
            merged_bucket = max(int(item[2]) for item in supported)
            baseline_context_work = sum(int(item[2]) for item in supported)
            merged_context_work = merged_bucket * len(supported)
            merge_supported = (
                merged_context_work
                <= baseline_context_work * self.max_context_waste_ratio
            )
        for request_id, length, context_bucket in candidates:
            if context_bucket is None:
                key = -length
            elif merge_supported:
                key = merged_bucket
            else:
                key = context_bucket
            grouped[key].append((request_id, length))
        return grouped

    def run_until_idle(
        self, *, max_iterations: int | None = None
    ) -> tuple[IterationResult, ...]:
        if max_iterations is not None and (
            type(max_iterations) is not int or max_iterations <= 0
        ):
            raise ValueError("max_iterations must be a positive int or None")
        results: list[IterationResult] = []
        while (
            self.scheduler.waiting_request_ids() or self.scheduler.running_request_ids()
        ):
            if max_iterations is not None and len(results) >= max_iterations:
                raise RuntimeError("continuous batching did not become idle in time")
            results.append(self.step())
        return tuple(results)

    def request_state(self, request_id: str) -> EngineRequestState:
        try:
            return self._states[request_id]
        except KeyError as error:
            raise KeyError(f"unknown engine request: {request_id!r}") from error

    def snapshot(self) -> EngineSnapshot:
        scheduler_snapshot = self.scheduler.snapshot()
        batch_total = sum(self._iteration_batch_sizes)
        iteration_count = len(self._iteration_batch_sizes)
        return EngineSnapshot(
            iterations=self._iteration,
            submitted_requests=scheduler_snapshot.submitted_requests,
            waiting_requests=scheduler_snapshot.waiting_requests,
            running_requests=scheduler_snapshot.running_requests,
            finished_requests=scheduler_snapshot.finished_requests,
            failed_requests=scheduler_snapshot.failed_requests,
            total_output_tokens=self._total_output_tokens,
            total_processed_requests=self._total_processed_requests,
            max_iteration_batch_size=(
                max(self._iteration_batch_sizes) if self._iteration_batch_sizes else 0
            ),
            mean_iteration_batch_size=(
                batch_total / iteration_count if iteration_count else 0.0
            ),
        )

    def _execute_prefill_group(
        self,
        request_ids: tuple[str, ...],
        *,
        start: int,
        chunk_length: int,
        finished: list[str],
        failed: list[str],
    ) -> int:
        requests = [
            self.scheduler.get_request(request_id) for request_id in request_ids
        ]
        slots = self._slots_for(requests)
        input_ids = torch.tensor(
            [
                request.prompt_token_ids[start : start + chunk_length]
                for request in requests
            ],
            device=next(self.executor.model.parameters()).device,
            dtype=torch.long,
        )
        try:
            if start == 0:
                output = self.executor.prefill(
                    input_ids,
                    slots,
                    last_token_only=self.prefill_last_token_only,
                )
            else:
                output = self.executor.extend_prefill(
                    input_ids,
                    slots,
                    last_token_only=self.prefill_last_token_only,
                )
        except Exception as error:  # noqa: BLE001 - request failure boundary
            self._fail_group(request_ids, "prefill", error, failed)
            return 0
        final_chunk = all(
            start + chunk_length == request.prompt_token_count
            for request in requests
        )
        if not final_chunk:
            return 0
        next_tokens = output.last_logits.argmax(dim=-1)
        for batch_index, request_id in enumerate(request_ids):
            state = self._states[request_id]
            state.prefilled = True
            request = requests[batch_index]
            if self.prefix_cache is not None:
                if request.slot_id is None:
                    raise RuntimeError("RUNNING request has no cache slot")
                self.prefix_cache.insert(
                    request.prompt_token_ids,
                    request.slot_id,
                    int(next_tokens[batch_index].item()),
                )
            self._record_output(
                request_id,
                int(next_tokens[batch_index].item()),
                finished,
            )
        return len(request_ids)

    def _execute_decode_group(
        self,
        request_ids: tuple[str, ...],
        finished: list[str],
        failed: list[str],
    ) -> int:
        requests = [
            self.scheduler.get_request(request_id) for request_id in request_ids
        ]
        slots = self._slots_for(requests)
        next_inputs = torch.tensor(
            [
                [self._states[request_id].generated_token_ids[-1]]
                for request_id in request_ids
            ],
            device=next(self.executor.model.parameters()).device,
            dtype=torch.long,
        )
        try:
            if self.decode_dispatcher is None:
                output = self.executor.decode(
                    next_inputs,
                    slots,
                    trusted_token_ids=True,
                )
                next_tokens = output.last_logits.argmax(dim=-1)
            elif self.greedy_argmax_in_graph:
                next_tokens = self.decode_dispatcher.decode_token_ids(
                    next_inputs,
                    slots,
                    trusted_token_ids=True,
                )
            else:
                output = self.decode_dispatcher.decode(
                    next_inputs,
                    slots,
                    trusted_token_ids=True,
                )
                next_tokens = output.last_logits.argmax(dim=-1)
        except Exception as error:  # noqa: BLE001 - request failure boundary
            self._fail_group(request_ids, "decode", error, failed)
            return 0
        for batch_index, request_id in enumerate(request_ids):
            self._record_output(
                request_id,
                int(next_tokens[batch_index].item()),
                finished,
            )
        return len(request_ids)

    def _record_output(
        self,
        request_id: str,
        token_id: int,
        finished: list[str],
    ) -> None:
        state = self._states[request_id]
        request = self.scheduler.get_request(request_id)
        state.generated_token_ids.append(token_id)
        reached_eos = token_id in state.eos_token_ids
        reached_length = state.output_token_count >= request.max_new_tokens
        if reached_eos or reached_length:
            state.finish_reason = "eos" if reached_eos else "length"
            self.scheduler.finish(request_id, state.finish_reason)
            finished.append(request_id)

    def _fail_group(
        self,
        request_ids: tuple[str, ...],
        phase: str,
        error: Exception,
        failed: list[str],
    ) -> None:
        detail = f"{phase} failed: {type(error).__name__}: {error}"
        for request_id in request_ids:
            request = self.scheduler.get_request(request_id)
            if request.status is RequestStatus.RUNNING:
                self.scheduler.fail(request_id, detail)
            state = self._states[request_id]
            state.finish_reason = "failed"
            state.error_detail = detail
            failed.append(request_id)

    @staticmethod
    def _slots_for(requests: Sequence[Request]) -> tuple[int, ...]:
        slots: list[int] = []
        for request in requests:
            if request.status is not RequestStatus.RUNNING or request.slot_id is None:
                raise RuntimeError("execution group contains a non-running request")
            slots.append(request.slot_id)
        return tuple(slots)
