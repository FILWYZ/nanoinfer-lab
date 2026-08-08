from __future__ import annotations

import unittest
from unittest import mock

import torch

from nanoinfer.config import ModelConfig, RuntimeConfig
from nanoinfer.continuous_batching import ContinuousBatchEngine
from nanoinfer.cuda_graph import CUDAGraphDecodeDispatcher
from nanoinfer.executor import ReferenceExecutor
from nanoinfer.model import NanoInferModel
from nanoinfer.paged_cache import ExactPrefixCache
from nanoinfer.scheduler import FCFSScheduler, RequestStatus, SchedulerConfig


def build_engine(
    *,
    max_batch_size: int = 3,
    max_num_tokens: int = 16,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    prefill_chunk_size: int | None = None,
) -> ContinuousBatchEngine:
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
        device=device,
        dtype=("float16" if dtype == torch.float16 else "float32"),
        max_batch_size=max_batch_size,
        max_sequence_length=16,
        cache_capacity_tokens=32,
        attention_backend="sdpa",
        cache_backend="paged",
        kv_block_size=4,
    )
    model = NanoInferModel(model_config).eval().to(device=device, dtype=dtype)
    executor = ReferenceExecutor(model, runtime)
    scheduler = FCFSScheduler(
        executor,
        SchedulerConfig(
            max_batch_size=max_batch_size,
            max_num_tokens=max_num_tokens,
        ),
    )
    return ContinuousBatchEngine(
        scheduler,
        prefill_chunk_size=prefill_chunk_size,
    )


class ContinuousBatchingTest(unittest.TestCase):
    def test_exact_prefix_cache_skips_repeated_prompt_prefill(self) -> None:
        engine = build_engine(max_batch_size=1)
        engine.prefix_cache = ExactPrefixCache(engine.executor.cache, capacity_tokens=8)
        prompt = (1, 2, 3, 4)
        engine.submit("first", prompt, max_new_tokens=1)
        first = engine.step()
        first_tokens = tuple(engine.request_state("first").generated_token_ids)
        self.assertEqual(first.prefill_groups[0].phase, "prefill")
        engine.submit("second", prompt, max_new_tokens=1)
        second = engine.step()
        self.assertEqual(second.prefill_groups[0].phase, "prefill")
        engine.submit("third", prompt, max_new_tokens=1)
        third = engine.step()
        self.assertEqual(third.prefill_groups[0].phase, "prefix_cache")
        self.assertEqual(
            tuple(engine.request_state("third").generated_token_ids), first_tokens
        )
        metrics = engine.prefix_cache.metrics()
        self.assertEqual((metrics.hits, metrics.misses), (1, 2))
        self.assertEqual(metrics.single_hit_rejections, 1)

    def test_chunked_prefill_advances_cache_without_emitting_early_token(self) -> None:
        engine = build_engine(max_batch_size=1, prefill_chunk_size=2)
        engine.submit("chunked", (1, 2, 3, 4, 5), max_new_tokens=1)
        first = engine.step()
        self.assertEqual(first.output_tokens, 0)
        self.assertEqual(first.prefill_groups[0].input_token_count, 2)
        self.assertEqual(first.running_request_ids, ("chunked",))
        request = engine.scheduler.get_request("chunked")
        self.assertEqual(engine.executor.cache.snapshot((request.slot_id,)).lengths, (2,))
        second = engine.step()
        self.assertEqual(second.output_tokens, 0)
        self.assertEqual(second.prefill_groups[0].cache_length_before, 2)
        third = engine.step()
        self.assertEqual(third.output_tokens, 1)
        self.assertEqual(third.finished_request_ids, ("chunked",))
        self.assertEqual(engine.request_state("chunked").output_token_count, 1)
        self.assertEqual(engine.executor.cache.metrics().allocated_blocks, 0)

    def test_chunked_prefill_generation_matches_one_shot(self) -> None:
        torch.manual_seed(20260808)
        one_shot = build_engine(max_batch_size=1)
        chunked = build_engine(max_batch_size=1, prefill_chunk_size=2)
        chunked.executor.model.load_state_dict(one_shot.executor.model.state_dict())
        prompt = (1, 2, 3, 4, 5)
        one_shot.submit("request", prompt, max_new_tokens=3)
        chunked.submit("request", prompt, max_new_tokens=3)
        one_shot.run_until_idle(max_iterations=4)
        chunked.run_until_idle(max_iterations=6)
        self.assertEqual(
            chunked.request_state("request").generated_token_ids,
            one_shot.request_state("request").generated_token_ids,
        )

    def test_chunked_prefill_and_decode_share_an_iteration(self) -> None:
        engine = build_engine(max_batch_size=2, prefill_chunk_size=2)
        engine.submit("decoding", (1, 2), max_new_tokens=3)
        engine.step()
        engine.submit("prefilling", (3, 4, 5, 6), max_new_tokens=1)
        mixed = engine.step()
        self.assertEqual(mixed.decode_groups[0].request_ids, ("decoding",))
        self.assertEqual(mixed.prefill_groups[0].request_ids, ("prefilling",))
        self.assertEqual(mixed.prefill_groups[0].input_token_count, 2)

    def test_same_length_requests_form_real_prefill_and_decode_batches(self) -> None:
        engine = build_engine(max_batch_size=2)
        engine.submit("r1", (1, 2, 3), max_new_tokens=2)
        engine.submit("r2", (4, 5, 6), max_new_tokens=2)

        first = engine.step()
        self.assertEqual(len(first.prefill_groups), 1)
        self.assertEqual(first.prefill_groups[0].request_ids, ("r1", "r2"))
        self.assertEqual(first.prefill_groups[0].batch_size, 2)
        second = engine.step()
        self.assertEqual(len(second.decode_groups), 1)
        self.assertEqual(second.decode_groups[0].request_ids, ("r1", "r2"))
        self.assertEqual(second.finished_request_ids, ("r1", "r2"))
        self.assertEqual(engine.executor.cache.metrics().allocated_blocks, 0)

    def test_mixed_lengths_coexist_and_are_regrouped_each_iteration(self) -> None:
        engine = build_engine(max_batch_size=2)
        engine.submit("short", (1, 2), max_new_tokens=3)
        engine.submit("long", (3, 4, 5, 6), max_new_tokens=3)
        first = engine.step()
        self.assertEqual(
            [group.cache_length_before for group in first.prefill_groups],
            [0, 0],
        )
        self.assertEqual(
            [group.input_token_count for group in first.prefill_groups],
            [2, 4],
        )
        second = engine.step()
        self.assertEqual(
            [group.cache_length_before for group in second.decode_groups],
            [2, 4],
        )
        self.assertEqual(second.running_request_ids, ("short", "long"))
        engine.step()
        self.assertFalse(engine.scheduler.running_request_ids())

    def test_static_dispatcher_coalesces_mixed_lengths_in_one_context_bucket(self) -> None:
        engine = build_engine(max_batch_size=2)
        engine.decode_dispatcher = CUDAGraphDecodeDispatcher(
            engine.executor,
            batch_buckets=(1, 2),
            context_buckets=(4, 8, 12, 16),
            mode="eager_static",
        )
        engine.submit("short", (1, 2), max_new_tokens=2)
        engine.submit("long", (3, 4, 5), max_new_tokens=2)
        engine.step()
        second = engine.step()
        self.assertEqual(len(second.decode_groups), 1)
        self.assertEqual(second.decode_groups[0].request_ids, ("short", "long"))
        self.assertEqual(second.decode_groups[0].cache_lengths_before, (2, 3))
        self.assertEqual(engine.decode_dispatcher.metrics().eager_static_calls, 1)

    def test_exact_grouping_switch_preserves_previous_behavior(self) -> None:
        engine = build_engine(max_batch_size=2)
        engine.decode_dispatcher = CUDAGraphDecodeDispatcher(
            engine.executor,
            batch_buckets=(1, 2),
            context_buckets=(4, 8, 12, 16),
            mode="eager_static",
        )
        engine.decode_grouping = "exact"
        engine.submit("short", (1, 2), max_new_tokens=2)
        engine.submit("long", (3, 4, 5), max_new_tokens=2)
        engine.step()
        second = engine.step()
        self.assertEqual(len(second.decode_groups), 2)
        self.assertEqual(
            [group.cache_lengths_before for group in second.decode_groups],
            [(2,), (3,)],
        )

    def test_adaptive_grouping_merges_adjacent_context_buckets(self) -> None:
        engine = build_engine(max_batch_size=2)
        engine.decode_grouping = "adaptive"
        engine.decode_dispatcher = CUDAGraphDecodeDispatcher(
            engine.executor,
            batch_buckets=(1, 2),
            context_buckets=(4, 8, 12, 16),
            mode="eager_static",
        )
        engine.submit("short", (1, 2, 3), max_new_tokens=2)
        engine.submit("long", (4, 5, 6, 7), max_new_tokens=2)
        engine.step()
        second = engine.step()
        self.assertEqual(len(second.decode_groups), 1)
        self.assertEqual(second.decode_groups[0].cache_lengths_before, (3, 4))

    def test_adaptive_grouping_rejects_excessive_context_padding(self) -> None:
        engine = build_engine(max_batch_size=2)
        engine.decode_grouping = "adaptive"
        engine.decode_dispatcher = CUDAGraphDecodeDispatcher(
            engine.executor,
            batch_buckets=(1, 2),
            context_buckets=(4, 16),
            mode="eager_static",
        )
        grouped = engine._group_decode_candidates(
            [("short", 3, 4), ("long", 15, 16)]
        )
        self.assertEqual(set(grouped), {4, 16})

    def test_new_requests_join_while_existing_requests_decode_and_exit(self) -> None:
        engine = build_engine(max_batch_size=2)
        engine.submit("r1", (1, 2), max_new_tokens=2)
        first = engine.step()
        self.assertEqual(first.prefill_groups[0].request_ids, ("r1",))

        engine.submit("r2", (3, 4, 5), max_new_tokens=3)
        second = engine.step()
        self.assertEqual(second.decode_groups[0].request_ids, ("r1",))
        self.assertEqual(second.prefill_groups[0].request_ids, ("r2",))
        self.assertEqual(second.finished_request_ids, ("r1",))

        engine.submit("r3", (6,), max_new_tokens=1)
        third = engine.step()
        self.assertEqual(third.decode_groups[0].request_ids, ("r2",))
        self.assertEqual(third.prefill_groups[0].request_ids, ("r3",))
        self.assertEqual(third.finished_request_ids, ("r3",))
        engine.run_until_idle(max_iterations=4)
        self.assertEqual(engine.executor.cache.metrics().allocated_blocks, 0)

    def test_zero_output_request_finishes_without_model_execution(self) -> None:
        engine = build_engine(max_batch_size=1)
        engine.submit("zero", (1, 2), max_new_tokens=0)
        result = engine.step()
        self.assertEqual(result.finished_request_ids, ("zero",))
        self.assertEqual(result.processed_requests, 0)
        self.assertEqual(engine.request_state("zero").generated_token_ids, [])
        self.assertEqual(
            engine.scheduler.get_request("zero").status,
            RequestStatus.FINISHED,
        )

    def test_decode_group_failure_marks_every_request_failed_and_frees_kv(self) -> None:
        engine = build_engine(max_batch_size=2)
        engine.submit("r1", (1, 2), max_new_tokens=3)
        engine.submit("r2", (3, 4), max_new_tokens=3)
        engine.step()
        with mock.patch.object(
            engine.executor,
            "decode",
            side_effect=RuntimeError("injected grouped decode failure"),
        ):
            result = engine.step()
        self.assertEqual(result.failed_request_ids, ("r1", "r2"))
        self.assertEqual(engine.scheduler.snapshot().failed_requests, 2)
        self.assertEqual(engine.scheduler.reserved_kv_tokens, 0)
        self.assertEqual(engine.executor.cache.metrics().allocated_blocks, 0)

    def test_snapshot_records_dynamic_batch_metrics(self) -> None:
        engine = build_engine(max_batch_size=2)
        engine.submit("r1", (1, 2), max_new_tokens=2)
        engine.submit("r2", (3, 4), max_new_tokens=2)
        results = engine.run_until_idle(max_iterations=3)
        snapshot = engine.snapshot()
        self.assertEqual(len(results), 2)
        self.assertEqual(snapshot.iterations, 2)
        self.assertEqual(snapshot.finished_requests, 2)
        self.assertEqual(snapshot.total_output_tokens, 4)
        self.assertEqual(snapshot.max_iteration_batch_size, 2)
        self.assertEqual(snapshot.mean_iteration_batch_size, 2.0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_fp16_dynamic_join_and_exit(self) -> None:
        engine = build_engine(
            max_batch_size=2,
            device="cuda:0",
            dtype=torch.float16,
        )
        engine.submit("cuda-1", (1, 2, 3), max_new_tokens=2)
        engine.step()
        engine.submit("cuda-2", (4, 5), max_new_tokens=2)
        mixed = engine.step()
        self.assertTrue(mixed.decode_groups)
        self.assertTrue(mixed.prefill_groups)
        engine.run_until_idle(max_iterations=3)
        torch.cuda.synchronize()
        self.assertEqual(engine.executor.cache.metrics().allocated_blocks, 0)


if __name__ == "__main__":
    unittest.main()
