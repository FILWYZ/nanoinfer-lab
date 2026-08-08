from __future__ import annotations

import unittest
from unittest import mock

import torch

from nanoinfer.config import ModelConfig, RuntimeConfig
from nanoinfer.executor import ReferenceExecutor
from nanoinfer.model import NanoInferModel
from nanoinfer.scheduler import (
    AdmissionBlockReason,
    FCFSScheduler,
    RequestStatus,
    SchedulerConfig,
)


class ManualClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def build_executor(
    *,
    backend: str = "paged",
    max_batch_size: int = 4,
    capacity: int = 32,
) -> ReferenceExecutor:
    model_config = ModelConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=16,
    )
    runtime = RuntimeConfig(
        device="cpu",
        dtype="float32",
        max_batch_size=max_batch_size,
        max_sequence_length=16,
        cache_capacity_tokens=(max_batch_size * 16 if backend == "fixed" else capacity),
        attention_backend="eager",
        cache_backend=backend,
        kv_block_size=4,
    )
    return ReferenceExecutor(NanoInferModel(model_config).eval(), runtime)


class SchedulerAdmissionTest(unittest.TestCase):
    def test_strict_fcfs_respects_per_round_token_budget(self) -> None:
        executor = build_executor()
        scheduler = FCFSScheduler(
            executor,
            SchedulerConfig(max_batch_size=2, max_num_tokens=6),
        )
        scheduler.submit("r1", (1, 2, 3, 4), max_new_tokens=4)
        scheduler.submit("r2", (5, 6, 7), max_new_tokens=1)
        scheduler.submit("r3", (8, 9), max_new_tokens=2)

        first = scheduler.schedule()
        self.assertEqual(first.admitted_request_ids, ("r1",))
        self.assertEqual(first.batch_token_count, 4)
        self.assertEqual(first.block_reason, AdmissionBlockReason.TOKEN_BUDGET)
        self.assertEqual(scheduler.waiting_request_ids(), ("r2", "r3"))

        scheduler.finish("r1")
        second = scheduler.schedule()
        self.assertEqual(second.admitted_request_ids, ("r2", "r3"))
        self.assertEqual(second.batch_token_count, 5)
        self.assertEqual(scheduler.running_request_ids(), ("r2", "r3"))

    def test_kv_budget_blocks_head_until_capacity_is_released(self) -> None:
        executor = build_executor(capacity=16)
        scheduler = FCFSScheduler(
            executor,
            SchedulerConfig(max_batch_size=4, max_num_tokens=16),
        )
        scheduler.submit("large", (1, 2, 3, 4), max_new_tokens=8)
        scheduler.submit("next", (5, 6, 7, 8), max_new_tokens=4)

        first = scheduler.schedule()
        self.assertEqual(first.admitted_request_ids, ("large",))
        self.assertEqual(first.reserved_kv_tokens, 12)
        self.assertEqual(first.block_reason, AdmissionBlockReason.KV_CAPACITY)
        scheduler.finish("large")
        second = scheduler.schedule()
        self.assertEqual(second.admitted_request_ids, ("next",))
        self.assertEqual(second.reserved_kv_tokens, 8)

    def test_batch_budget_limits_running_requests(self) -> None:
        scheduler = FCFSScheduler(
            build_executor(),
            SchedulerConfig(max_batch_size=1, max_num_tokens=16),
        )
        scheduler.submit("r1", (1,), max_new_tokens=1)
        scheduler.submit("r2", (2,), max_new_tokens=1)
        decision = scheduler.schedule()
        self.assertEqual(decision.admitted_request_ids, ("r1",))
        self.assertEqual(decision.block_reason, AdmissionBlockReason.BATCH_CAPACITY)

    def test_fixed_backend_reserves_one_full_slot_per_request(self) -> None:
        executor = build_executor(backend="fixed", max_batch_size=2)
        scheduler = FCFSScheduler(
            executor,
            SchedulerConfig(max_batch_size=2, max_num_tokens=8),
        )
        request = scheduler.submit("fixed", (1, 2), max_new_tokens=1)
        self.assertEqual(request.reserved_kv_tokens, 16)
        decision = scheduler.schedule()
        self.assertEqual(decision.reserved_kv_tokens, 16)

    def test_invalid_or_unexecutable_requests_are_rejected_at_submit(self) -> None:
        scheduler = FCFSScheduler(
            build_executor(),
            SchedulerConfig(max_batch_size=2, max_num_tokens=4),
        )
        with self.assertRaisesRegex(ValueError, "max_num_tokens"):
            scheduler.submit("too-wide", (1, 2, 3, 4, 5), max_new_tokens=0)
        with self.assertRaisesRegex(ValueError, "runtime capacity"):
            scheduler.submit("too-long", (1, 2, 3, 4), max_new_tokens=13)
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            scheduler.submit("bad-token", (32,), max_new_tokens=0)
        scheduler.submit("duplicate", (1,), max_new_tokens=0)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            scheduler.submit("duplicate", (1,), max_new_tokens=0)


class SchedulerLifecycleTest(unittest.TestCase):
    def test_prefill_decode_finish_releases_real_paged_blocks(self) -> None:
        executor = build_executor()
        scheduler = FCFSScheduler(
            executor,
            SchedulerConfig(max_batch_size=2, max_num_tokens=8),
        )
        scheduler.submit("request", (1, 2, 3), max_new_tokens=3)
        scheduler.schedule()
        prefill = scheduler.execute_prefill("request")
        self.assertEqual(prefill.cache.lengths, (3,))
        decoded = scheduler.execute_decode("request", 4)
        self.assertEqual(decoded.cache.lengths, (4,))
        self.assertGreater(executor.cache.metrics().allocated_blocks, 0)

        request = scheduler.finish("request", "eos")
        self.assertEqual(request.status, RequestStatus.FINISHED)
        self.assertIsNone(request.slot_id)
        self.assertEqual(scheduler.reserved_kv_tokens, 0)
        self.assertEqual(executor.cache.metrics().allocated_blocks, 0)

    def test_decode_failure_marks_failed_and_releases_resources(self) -> None:
        executor = build_executor()
        scheduler = FCFSScheduler(
            executor,
            SchedulerConfig(max_batch_size=1, max_num_tokens=8),
        )
        scheduler.submit("bad-decode", (1, 2, 3), max_new_tokens=2)
        scheduler.schedule()
        scheduler.execute_prefill("bad-decode")
        with self.assertRaisesRegex(ValueError, "token_id"):
            scheduler.execute_decode("bad-decode", 999)
        request = scheduler.get_request("bad-decode")
        self.assertEqual(request.status, RequestStatus.FAILED)
        self.assertIn("decode failed", request.terminal_detail or "")
        self.assertEqual(scheduler.reserved_kv_tokens, 0)
        self.assertEqual(executor.cache.metrics().allocated_blocks, 0)

    def test_prefill_failure_is_converted_to_failed_without_slot_leak(self) -> None:
        executor = build_executor()
        scheduler = FCFSScheduler(
            executor,
            SchedulerConfig(max_batch_size=1, max_num_tokens=8),
        )
        scheduler.submit("failure", (1, 2), max_new_tokens=2)
        scheduler.schedule()
        with (
            mock.patch.object(
                executor,
                "prefill",
                side_effect=RuntimeError("injected prefill failure"),
            ),
            self.assertRaisesRegex(RuntimeError, "injected"),
        ):
            scheduler.execute_prefill("failure")
        self.assertEqual(
            scheduler.get_request("failure").status,
            RequestStatus.FAILED,
        )
        self.assertEqual(scheduler.reserved_kv_tokens, 0)
        self.assertEqual(executor.lease_slots(4), (0, 1, 2, 3))

    def test_waiting_and_running_terminal_paths_update_metrics(self) -> None:
        clock = ManualClock()
        scheduler = FCFSScheduler(
            build_executor(),
            SchedulerConfig(max_batch_size=2, max_num_tokens=8),
            clock=clock,
        )
        scheduler.submit("cancelled", (1,), max_new_tokens=1)
        scheduler.submit("timed-out", (2,), max_new_tokens=1)
        scheduler.cancel("cancelled", "client")
        clock.advance(0.25)
        scheduler.schedule()
        scheduler.timeout("timed-out", "deadline")

        snapshot = scheduler.snapshot()
        self.assertEqual(snapshot.cancelled_requests, 1)
        self.assertEqual(snapshot.timeout_requests, 1)
        self.assertEqual(snapshot.waiting_requests, 0)
        self.assertEqual(snapshot.running_requests, 0)
        self.assertEqual(snapshot.queue_latencies_s, (0.25,))
        self.assertEqual(snapshot.kv_reservation_utilization, 0.0)

    def test_terminal_transition_cannot_happen_twice(self) -> None:
        scheduler = FCFSScheduler(
            build_executor(),
            SchedulerConfig(max_batch_size=1, max_num_tokens=8),
        )
        scheduler.submit("request", (1,), max_new_tokens=1)
        scheduler.cancel("request")
        with self.assertRaisesRegex(RuntimeError, "terminal"):
            scheduler.fail("request")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_fp16_scheduler_lifecycle_releases_paged_blocks(self) -> None:
        model_config = ModelConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=16,
        )
        runtime = RuntimeConfig(
            device="cuda:0",
            dtype="float16",
            max_batch_size=2,
            max_sequence_length=16,
            cache_capacity_tokens=16,
            attention_backend="sdpa",
            cache_backend="paged",
            kv_block_size=4,
        )
        model = (
            NanoInferModel(model_config).eval().to(device="cuda:0", dtype=torch.float16)
        )
        executor = ReferenceExecutor(model, runtime)
        scheduler = FCFSScheduler(
            executor,
            SchedulerConfig(max_batch_size=2, max_num_tokens=8),
        )
        scheduler.submit("cuda", (1, 2, 3, 4), max_new_tokens=4)
        scheduler.schedule()
        scheduler.execute_prefill("cuda")
        scheduler.execute_decode("cuda", 5)
        scheduler.finish("cuda")
        torch.cuda.synchronize()
        self.assertEqual(executor.cache.metrics().allocated_blocks, 0)
        self.assertEqual(scheduler.reserved_kv_tokens, 0)


if __name__ == "__main__":
    unittest.main()
