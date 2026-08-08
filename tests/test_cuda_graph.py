from __future__ import annotations

import unittest
from unittest import mock

import torch

from nanoinfer.config import ModelConfig, RuntimeConfig
from nanoinfer.continuous_batching import ContinuousBatchEngine
from nanoinfer.cuda_graph import CUDAGraphDecodeDispatcher
from nanoinfer.executor import ReferenceExecutor
from nanoinfer.model import NanoInferModel
from nanoinfer.scheduler import FCFSScheduler, SchedulerConfig


def build_executor(
    *,
    max_batch_size: int = 4,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> ReferenceExecutor:
    model_config = ModelConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=12,
    )
    runtime = RuntimeConfig(
        device=device,
        dtype="float16" if dtype == torch.float16 else "float32",
        max_batch_size=max_batch_size,
        max_sequence_length=12,
        cache_capacity_tokens=48,
        attention_backend="sdpa",
        cache_backend="paged",
        kv_block_size=4,
    )
    model = NanoInferModel(model_config).eval().to(device=device, dtype=dtype)
    return ReferenceExecutor(model, runtime)


class StaticPagedDecodeTest(unittest.TestCase):
    def test_greedy_static_output_matches_logits_argmax(self) -> None:
        torch.manual_seed(20260808)
        logits_executor = build_executor(max_batch_size=2)
        greedy_executor = build_executor(max_batch_size=2)
        greedy_executor.model.load_state_dict(logits_executor.model.state_dict())
        logits_slots = logits_executor.lease_slots(2)
        greedy_slots = greedy_executor.lease_slots(2)
        prompt = torch.tensor([[1, 2, 3], [4, 5, 6]])
        logits_executor.prefill(prompt, logits_slots)
        greedy_executor.prefill(prompt, greedy_slots)
        logits_dispatcher = CUDAGraphDecodeDispatcher(
            logits_executor,
            batch_buckets=(1, 2),
            context_buckets=(4, 8, 12),
            mode="eager_static",
        )
        greedy_dispatcher = CUDAGraphDecodeDispatcher(
            greedy_executor,
            batch_buckets=(1, 2),
            context_buckets=(4, 8, 12),
            mode="eager_static",
        )
        inputs = torch.tensor([[7], [8]])
        expected = logits_dispatcher.decode(inputs, logits_slots).last_logits.argmax(
            dim=-1
        )
        actual = greedy_dispatcher.decode_token_ids(inputs, greedy_slots)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        self.assertEqual(greedy_executor.cache.snapshot(greedy_slots).lengths, (4, 4))

    def test_ragged_static_decode_matches_independent_reference_rows(self) -> None:
        torch.manual_seed(20260808)
        reference = build_executor(max_batch_size=2)
        ragged = build_executor(max_batch_size=2)
        ragged.model.load_state_dict(reference.model.state_dict())
        reference_slots = reference.lease_slots(2)
        ragged_slots = ragged.lease_slots(2)
        reference.prefill(torch.tensor([[1, 2]]), (reference_slots[0],))
        reference.prefill(torch.tensor([[3, 4, 5, 6]]), (reference_slots[1],))
        ragged.prefill(torch.tensor([[1, 2]]), (ragged_slots[0],))
        ragged.prefill(torch.tensor([[3, 4, 5, 6]]), (ragged_slots[1],))
        expected_rows = [
            reference.decode(torch.tensor([[7]]), (slot,)).last_logits
            for slot in reference_slots
        ]
        dispatcher = CUDAGraphDecodeDispatcher(
            ragged,
            batch_buckets=(1, 2),
            context_buckets=(4, 8, 12),
            mode="eager_static",
        )
        actual = dispatcher.decode(torch.tensor([[7], [7]]), ragged_slots)
        torch.testing.assert_close(
            actual.last_logits,
            torch.cat(expected_rows),
            atol=5e-3,
            rtol=5e-3,
        )
        self.assertEqual(actual.cache.lengths, (3, 5))
        self.assertEqual(dispatcher.metrics().eager_static_calls, 1)

    def test_multistep_padded_bucket_matches_reference_across_block_boundary(
        self,
    ) -> None:
        torch.manual_seed(20260808)
        reference = build_executor()
        static = build_executor()
        static.model.load_state_dict(reference.model.state_dict())
        reference_slots = reference.lease_slots(3)
        static_slots = static.lease_slots(3)
        prompt = torch.tensor(
            [[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=torch.long
        )
        reference.prefill(prompt, reference_slots)
        static.prefill(prompt, static_slots)
        dispatcher = CUDAGraphDecodeDispatcher(
            static,
            batch_buckets=(1, 2, 4),
            context_buckets=(4, 8, 12),
            mode="eager_static",
        )

        tokens = torch.tensor([[10], [11], [12]], dtype=torch.long)
        for expected_length in (4, 5, 6):
            expected = reference.decode(tokens, reference_slots)
            actual = dispatcher.decode(tokens, static_slots)
            for layer_index in range(reference.model.config.num_hidden_layers):
                expected_kv = reference.cache.read_layer(layer_index, reference_slots)
                actual_kv = static.cache.read_layer(layer_index, static_slots)
                torch.testing.assert_close(actual_kv[0], expected_kv[0])
                torch.testing.assert_close(actual_kv[1], expected_kv[1])
            torch.testing.assert_close(
                actual.logits,
                expected.logits,
                atol=5e-3,
                rtol=5e-3,
            )
            torch.testing.assert_close(
                actual.last_logits.argmax(dim=-1),
                expected.last_logits.argmax(dim=-1),
                atol=0,
                rtol=0,
            )
            self.assertEqual(actual.cache.lengths, (expected_length,) * 3)
            tokens = expected.last_logits.argmax(dim=-1, keepdim=True)

        metrics = dispatcher.metrics()
        self.assertEqual(metrics.eager_static_calls, 3)
        self.assertEqual(metrics.fallback_calls, 0)

    def test_failed_static_replay_aborts_boundary_allocation(self) -> None:
        executor = build_executor(max_batch_size=1)
        slots = executor.lease_slots(1)
        executor.prefill(torch.tensor([[1, 2, 3, 4]]), slots)
        dispatcher = CUDAGraphDecodeDispatcher(
            executor,
            batch_buckets=(1,),
            context_buckets=(4, 8, 12),
            mode="eager_static",
        )
        before = executor.cache.metrics()
        with mock.patch.object(
            dispatcher,
            "_run_bucket",
            side_effect=RuntimeError("injected replay failure"),
        ), self.assertRaisesRegex(RuntimeError, "injected replay failure"):
            dispatcher.decode(torch.tensor([[5]]), slots)
        after = executor.cache.metrics()
        self.assertEqual(executor.cache.snapshot(slots).lengths, (4,))
        self.assertEqual(after.allocated_blocks, before.allocated_blocks)

    def test_failed_ragged_replay_aborts_every_row_allocation(self) -> None:
        executor = build_executor(max_batch_size=2)
        slots = executor.lease_slots(2)
        executor.prefill(torch.tensor([[1, 2, 3, 4]]), (slots[0],))
        executor.prefill(torch.tensor([[5, 6, 7]]), (slots[1],))
        dispatcher = CUDAGraphDecodeDispatcher(
            executor,
            batch_buckets=(1, 2),
            context_buckets=(4, 8, 12),
            mode="eager_static",
        )
        before = executor.cache.metrics()
        with mock.patch.object(
            dispatcher,
            "_run_bucket",
            side_effect=RuntimeError("injected ragged replay failure"),
        ), self.assertRaisesRegex(RuntimeError, "injected ragged replay failure"):
            dispatcher.decode(torch.tensor([[8], [9]]), slots)
        self.assertEqual(executor.cache.snapshot(slots).lengths, (4, 3))
        self.assertEqual(
            executor.cache.metrics().allocated_blocks, before.allocated_blocks
        )

    def test_out_of_bucket_context_falls_back_to_reference_decode(self) -> None:
        executor = build_executor(max_batch_size=1)
        slots = executor.lease_slots(1)
        executor.prefill(torch.tensor([[1, 2, 3, 4]]), slots)
        dispatcher = CUDAGraphDecodeDispatcher(
            executor,
            batch_buckets=(1,),
            context_buckets=(4,),
            mode="eager_static",
        )
        output = dispatcher.decode(torch.tensor([[5]]), slots)
        self.assertEqual(output.cache.lengths, (5,))
        self.assertEqual(dispatcher.metrics().fallback_calls, 1)

    def test_continuous_batching_uses_configured_static_dispatcher(self) -> None:
        executor = build_executor(max_batch_size=2)
        scheduler = FCFSScheduler(
            executor,
            SchedulerConfig(max_batch_size=2, max_num_tokens=16),
        )
        dispatcher = CUDAGraphDecodeDispatcher(
            executor,
            batch_buckets=(1, 2),
            context_buckets=(4, 8, 12),
            mode="eager_static",
        )
        engine = ContinuousBatchEngine(
            scheduler,
            decode_dispatcher=dispatcher,
        )
        engine.submit("r1", (1, 2, 3), max_new_tokens=2)
        engine.submit("r2", (4, 5, 6), max_new_tokens=2)
        engine.step()
        result = engine.step()
        self.assertEqual(result.finished_request_ids, ("r1", "r2"))
        self.assertEqual(dispatcher.metrics().eager_static_calls, 1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_graph_greedy_argmax_matches_logits_graph(self) -> None:
        torch.manual_seed(20260808)
        logits_executor = build_executor(
            max_batch_size=2, device="cuda", dtype=torch.float16
        )
        greedy_executor = build_executor(
            max_batch_size=2, device="cuda", dtype=torch.float16
        )
        greedy_executor.model.load_state_dict(logits_executor.model.state_dict())
        logits_slots = logits_executor.lease_slots(2)
        greedy_slots = greedy_executor.lease_slots(2)
        prompt = torch.tensor([[1, 2, 3], [4, 5, 6]], device="cuda")
        logits_executor.prefill(prompt, logits_slots)
        greedy_executor.prefill(prompt, greedy_slots)
        logits_dispatcher = CUDAGraphDecodeDispatcher(
            logits_executor,
            batch_buckets=(1, 2),
            context_buckets=(4, 8, 12),
            mode="cuda_graph",
        )
        greedy_dispatcher = CUDAGraphDecodeDispatcher(
            greedy_executor,
            batch_buckets=(1, 2),
            context_buckets=(4, 8, 12),
            mode="cuda_graph",
        )
        inputs = torch.tensor([[7], [8]], device="cuda")
        expected = logits_dispatcher.decode(inputs, logits_slots).last_logits.argmax(
            dim=-1
        )
        actual = greedy_dispatcher.decode_token_ids(inputs, greedy_slots)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        self.assertEqual(greedy_dispatcher.metrics().greedy_replays, 1)
        self.assertEqual(greedy_dispatcher.metrics().logits_replays, 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_graph_ragged_rows_match_independent_reference(self) -> None:
        torch.manual_seed(20260808)
        reference = build_executor(max_batch_size=2, device="cuda", dtype=torch.float16)
        graphed = build_executor(max_batch_size=2, device="cuda", dtype=torch.float16)
        graphed.model.load_state_dict(reference.model.state_dict())
        reference_slots = reference.lease_slots(2)
        graphed_slots = graphed.lease_slots(2)
        for executor, slots in (
            (reference, reference_slots),
            (graphed, graphed_slots),
        ):
            executor.prefill(
                torch.tensor([[1, 2]], device="cuda"), (slots[0],)
            )
            executor.prefill(
                torch.tensor([[3, 4, 5, 6]], device="cuda"), (slots[1],)
            )
        expected = torch.cat(
            [
                reference.decode(
                    torch.tensor([[7]], device="cuda"), (slot,)
                ).last_logits
                for slot in reference_slots
            ]
        )
        dispatcher = CUDAGraphDecodeDispatcher(
            graphed,
            batch_buckets=(1, 2),
            context_buckets=(4, 8, 12),
            mode="cuda_graph",
        )
        actual = dispatcher.decode(
            torch.tensor([[7], [7]], device="cuda"), graphed_slots
        )
        torch.testing.assert_close(actual.last_logits, expected, atol=5e-3, rtol=5e-3)
        self.assertEqual(actual.cache.lengths, (3, 5))
        self.assertEqual(dispatcher.metrics().replays, 1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_graph_replays_and_matches_eager_paged_decode(self) -> None:
        torch.manual_seed(20260808)
        reference = build_executor(max_batch_size=2, device="cuda", dtype=torch.float16)
        graphed = build_executor(max_batch_size=2, device="cuda", dtype=torch.float16)
        graphed.model.load_state_dict(reference.model.state_dict())
        reference_slots = reference.lease_slots(2)
        graphed_slots = graphed.lease_slots(2)
        prompt = torch.tensor([[1, 2, 3], [4, 5, 6]], device="cuda")
        reference.prefill(prompt, reference_slots)
        graphed.prefill(prompt, graphed_slots)
        dispatcher = CUDAGraphDecodeDispatcher(
            graphed,
            batch_buckets=(1, 2),
            context_buckets=(4, 8, 12),
            mode="cuda_graph",
        )

        tokens = torch.tensor([[7], [8]], device="cuda")
        for expected_length in (4, 5, 6):
            expected = reference.decode(tokens, reference_slots)
            actual = dispatcher.decode(tokens, graphed_slots)
            torch.testing.assert_close(
                actual.logits,
                expected.logits,
                atol=5e-3,
                rtol=5e-3,
            )
            torch.testing.assert_close(
                actual.last_logits.argmax(dim=-1),
                expected.last_logits.argmax(dim=-1),
                atol=0,
                rtol=0,
            )
            self.assertEqual(actual.cache.lengths, (expected_length,) * 2)
            tokens = expected.last_logits.argmax(dim=-1, keepdim=True)
        self.assertEqual(dispatcher.metrics().captures, 2)
        self.assertEqual(dispatcher.metrics().replays, 3)


if __name__ == "__main__":
    unittest.main()
