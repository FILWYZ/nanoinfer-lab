from __future__ import annotations

import unittest
from dataclasses import replace
from unittest import mock

import torch

from nanoinfer.cache import KVCacheStorage
from nanoinfer.config import ModelConfig, RuntimeConfig
from nanoinfer.executor import ReferenceExecutor
from nanoinfer.model import NanoInferModel
from nanoinfer.paged_cache import (
    BlockAllocator,
    BlockTable,
    ExactPrefixCache,
    PagedKVCacheStorage,
)


def model_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=8,
    )


def runtime_config(
    backend: str,
    *,
    max_batch_size: int = 2,
    capacity: int = 16,
) -> RuntimeConfig:
    return RuntimeConfig(
        device="cpu",
        dtype="float32",
        max_batch_size=max_batch_size,
        max_sequence_length=8,
        cache_capacity_tokens=capacity,
        attention_backend="eager",
        cache_backend=backend,
        kv_block_size=4,
    )


class BlockManagementTest(unittest.TestCase):
    def test_allocator_reference_counts_shared_blocks(self) -> None:
        allocator = BlockAllocator(2)
        blocks = allocator.allocate(1)
        allocator.retain(blocks)
        self.assertEqual(allocator.refcount(blocks[0]), 2)
        allocator.free(blocks)
        self.assertEqual(allocator.refcount(blocks[0]), 1)
        self.assertEqual(allocator.allocated_blocks, 1)
        allocator.free(blocks)
        self.assertEqual(allocator.allocated_blocks, 0)
        self.assertEqual(allocator.free_blocks, 2)

    def test_allocator_is_atomic_and_deterministically_reuses_blocks(self) -> None:
        allocator = BlockAllocator(3)
        first = allocator.allocate(2)
        self.assertEqual(first, (0, 1))
        with self.assertRaisesRegex(RuntimeError, "out of blocks"):
            allocator.allocate(2)
        self.assertEqual(allocator.allocated_blocks, 2)
        allocator.free((0,))
        self.assertEqual(allocator.allocate(1), (0,))
        with self.assertRaisesRegex(RuntimeError, "not allocated"):
            allocator.free((2,))

    def test_block_table_maps_across_boundaries(self) -> None:
        table = BlockTable(max_blocks=3)
        table.extend((7, 2))
        self.assertEqual(table.physical_location(0, 4), (7, 0))
        self.assertEqual(table.physical_location(3, 4), (7, 3))
        self.assertEqual(table.physical_location(4, 4), (2, 0))
        self.assertEqual(table.physical_location(7, 4), (2, 3))


class PagedKVCacheTest(unittest.TestCase):
    def build_cache(self, *, capacity: int = 16) -> PagedKVCacheStorage:
        return PagedKVCacheStorage(
            model_config(),
            runtime_config("paged", capacity=capacity),
            device=torch.device("cpu"),
            dtype=torch.float32,
        )

    def test_cross_block_append_read_release_and_reuse(self) -> None:
        cache = self.build_cache()
        slots = cache.lease(1)
        first_keys = [torch.randn(1, 2, 3, 4) for _ in range(2)]
        first_values = [torch.randn(1, 2, 3, 4) for _ in range(2)]
        cache.append_all_layers(
            slots,
            expected_start=0,
            layer_keys=first_keys,
            layer_values=first_values,
        )
        second_keys = [torch.randn(1, 2, 3, 4) for _ in range(2)]
        second_values = [torch.randn(1, 2, 3, 4) for _ in range(2)]
        cache.append_all_layers(
            slots,
            expected_start=3,
            layer_keys=second_keys,
            layer_values=second_values,
        )
        keys, values = cache.read_layer(1, slots)
        torch.testing.assert_close(
            keys, torch.cat((first_keys[1], second_keys[1]), dim=2)
        )
        torch.testing.assert_close(
            values,
            torch.cat((first_values[1], second_values[1]), dim=2),
        )
        allocated = tuple(cache.request_state(slots[0]).block_table.block_ids)
        self.assertEqual(allocated, (0, 1))
        cache.release(slots)
        self.assertEqual(cache.metrics().allocated_blocks, 0)
        reused = cache.lease(1)
        retry_keys = [torch.randn(1, 2, 1, 4) for _ in range(2)]
        cache.append_all_layers(
            reused,
            expected_start=0,
            layer_keys=retry_keys,
            layer_values=retry_keys,
        )
        self.assertEqual(cache.request_state(reused[0]).block_table.block_ids, [0])

    def test_oom_does_not_mutate_lengths_or_leak_blocks(self) -> None:
        cache = self.build_cache(capacity=8)
        slots = cache.lease(2)
        initial = [torch.randn(2, 2, 4, 4) for _ in range(2)]
        cache.append_all_layers(
            slots,
            expected_start=0,
            layer_keys=initial,
            layer_values=initial,
        )
        before = cache.metrics()
        overflow = [torch.randn(2, 2, 1, 4) for _ in range(2)]
        with self.assertRaisesRegex(RuntimeError, "out of blocks"):
            cache.append_all_layers(
                slots,
                expected_start=4,
                layer_keys=overflow,
                layer_values=overflow,
            )
        self.assertEqual(cache.snapshot(slots).lengths, (4, 4))
        self.assertEqual(cache.metrics().allocated_blocks, before.allocated_blocks)

    def test_metrics_distinguish_pool_utilization_from_block_efficiency(self) -> None:
        cache = self.build_cache()
        slots = cache.lease(1)
        values = [torch.randn(1, 2, 3, 4) for _ in range(2)]
        cache.append_all_layers(
            slots,
            expected_start=0,
            layer_keys=values,
            layer_values=values,
        )
        metrics = cache.metrics()
        self.assertEqual(metrics.used_tokens, 3)
        self.assertEqual(metrics.allocated_capacity_tokens, 4)
        self.assertEqual(metrics.utilization, 3 / 16)
        self.assertEqual(metrics.reservation_efficiency, 3 / 4)

    def test_request_states_can_own_different_logical_lengths(self) -> None:
        cache = self.build_cache()
        slots = cache.lease(2)
        for slot, length in zip(slots, (3, 5)):
            values = [torch.randn(1, 2, length, 4) for _ in range(2)]
            cache.append_all_layers(
                (slot,),
                expected_start=0,
                layer_keys=values,
                layer_values=values,
            )
        self.assertEqual(cache.snapshot(slots).lengths, (3, 5))
        with self.assertRaisesRegex(ValueError, "equal cache lengths"):
            cache.common_length(slots)


class PagedExecutionTest(unittest.TestCase):
    def test_exact_prefix_cache_restores_private_tail_and_next_token(self) -> None:
        torch.manual_seed(9)
        executor = ReferenceExecutor(
            NanoInferModel(model_config()).eval(), runtime_config("paged")
        )
        cache = ExactPrefixCache(executor.cache, capacity_tokens=8)
        prompt = torch.tensor([[1, 2, 3, 4, 5, 6]])
        source_slot = executor.lease_slots(1)
        source = executor.prefill(prompt, source_slot, last_token_only=True)
        next_token = int(source.last_logits.argmax(dim=-1).item())
        expected_kv = [
            tuple(tensor.clone() for tensor in executor.cache.read_layer(layer, source_slot))
            for layer in range(executor.model.config.num_hidden_layers)
        ]
        self.assertFalse(
            cache.insert(tuple(prompt[0].tolist()), source_slot[0], next_token)
        )
        self.assertTrue(
            cache.insert(tuple(prompt[0].tolist()), source_slot[0], next_token)
        )
        executor.release_slots(source_slot)

        restored_slot = executor.lease_slots(1)
        entry = cache.restore(tuple(prompt[0].tolist()), restored_slot[0])
        self.assertIsNotNone(entry)
        self.assertEqual(entry.next_token_id, next_token)
        self.assertEqual(executor.cache.snapshot(restored_slot).lengths, (6,))
        for layer, expected in enumerate(expected_kv):
            actual = executor.cache.read_layer(layer, restored_slot)
            torch.testing.assert_close(actual[0], expected[0])
            torch.testing.assert_close(actual[1], expected[1])
        executor.release_slots(restored_slot)
        cache.clear()
        self.assertEqual(executor.cache.metrics().allocated_blocks, 0)

    def test_exact_prefix_cache_shares_full_blocks_until_lru_eviction(self) -> None:
        executor = ReferenceExecutor(
            NanoInferModel(model_config()).eval(), runtime_config("paged")
        )
        cache = ExactPrefixCache(executor.cache, capacity_tokens=4)
        prompt = torch.tensor([[1, 2, 3, 4]])
        source_slot = executor.lease_slots(1)
        output = executor.prefill(prompt, source_slot, last_token_only=True)
        token = int(output.last_logits.argmax(dim=-1).item())
        block_id = executor.cache.request_state(source_slot[0]).block_table.block_ids[0]
        cache.insert(tuple(prompt[0].tolist()), source_slot[0], token)
        cache.insert(tuple(prompt[0].tolist()), source_slot[0], token)
        self.assertEqual(executor.cache.allocator.refcount(block_id), 2)
        executor.release_slots(source_slot)
        self.assertEqual(executor.cache.allocator.refcount(block_id), 1)
        restored = executor.lease_slots(1)
        cache.restore(tuple(prompt[0].tolist()), restored[0])
        self.assertEqual(
            executor.cache.request_state(restored[0]).block_table.block_ids[0],
            block_id,
        )
        executor.release_slots(restored)
        cache.clear()
        self.assertEqual(executor.cache.metrics().allocated_blocks, 0)

    def test_last_token_only_prefill_matches_full_logits_tail(self) -> None:
        torch.manual_seed(10)
        model = NanoInferModel(model_config()).eval()
        full = ReferenceExecutor(model, runtime_config("paged"))
        optimized = ReferenceExecutor(model, runtime_config("paged"))
        prompt = torch.tensor([[1, 2, 3], [4, 5, 6]])
        full_output = full.prefill(prompt, full.lease_slots(2))
        optimized_output = optimized.prefill(
            prompt,
            optimized.lease_slots(2),
            last_token_only=True,
        )
        self.assertEqual(optimized_output.logits.shape, (2, 1, 32))
        torch.testing.assert_close(
            optimized_output.last_logits,
            full_output.last_logits,
        )
        self.assertEqual(optimized_output.cache.lengths, (3, 3))

    def test_paged_logits_match_fixed_across_a_block_boundary(self) -> None:
        torch.manual_seed(11)
        model = NanoInferModel(model_config()).eval()
        fixed = ReferenceExecutor(model, runtime_config("fixed"))
        paged = ReferenceExecutor(model, runtime_config("paged"))
        fixed_slots = fixed.lease_slots(2)
        paged_slots = paged.lease_slots(2)
        prompt = torch.tensor([[1, 2, 3], [4, 5, 6]])
        fixed_output = fixed.prefill(prompt, fixed_slots)
        paged_output = paged.prefill(prompt, paged_slots)
        torch.testing.assert_close(paged_output.logits, fixed_output.logits)
        for tokens in (torch.tensor([[7], [8]]), torch.tensor([[9], [10]])):
            fixed_output = fixed.decode(tokens, fixed_slots)
            paged_output = paged.decode(tokens, paged_slots)
            torch.testing.assert_close(paged_output.logits, fixed_output.logits)
        self.assertEqual(paged_output.cache.lengths, (5, 5))

    def test_model_failure_rolls_back_new_blocks(self) -> None:
        torch.manual_seed(17)
        executor = ReferenceExecutor(
            NanoInferModel(model_config()).eval(),
            runtime_config("paged"),
        )
        slots = executor.lease_slots(1)
        with (
            mock.patch.object(
                executor.model.layers[1],
                "forward_cached_deferred",
                side_effect=RuntimeError("injected layer failure"),
            ),
            self.assertRaisesRegex(RuntimeError, "injected"),
        ):
            executor.prefill(torch.tensor([[1, 2, 3]]), slots)
        self.assertEqual(executor.cache.snapshot(slots).lengths, (0,))
        self.assertEqual(executor.cache.metrics().allocated_blocks, 0)

    def test_executor_selects_the_requested_backend(self) -> None:
        model = NanoInferModel(model_config()).eval()
        fixed = ReferenceExecutor(model, runtime_config("fixed"))
        paged = ReferenceExecutor(model, runtime_config("paged"))
        self.assertIsInstance(fixed.cache, KVCacheStorage)
        self.assertIsInstance(paged.cache, PagedKVCacheStorage)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_fp16_paged_logits_match_fixed(self) -> None:
        torch.manual_seed(23)
        model = (
            NanoInferModel(model_config())
            .eval()
            .to(device="cuda:0", dtype=torch.float16)
        )
        fixed_runtime = replace(
            runtime_config("fixed"),
            device="cuda:0",
            dtype="float16",
        )
        paged_runtime = replace(
            runtime_config("paged"),
            device="cuda:0",
            dtype="float16",
        )
        fixed = ReferenceExecutor(model, fixed_runtime)
        paged = ReferenceExecutor(model, paged_runtime)
        fixed_slots = fixed.lease_slots(1)
        paged_slots = paged.lease_slots(1)
        prompt = torch.tensor([[1, 2, 3, 4]], device="cuda:0")
        fixed_output = fixed.prefill(prompt, fixed_slots)
        paged_output = paged.prefill(prompt, paged_slots)
        torch.testing.assert_close(
            paged_output.logits,
            fixed_output.logits,
            atol=2e-3,
            rtol=2e-3,
        )
        next_tokens = torch.tensor([[5]], device="cuda:0")
        fixed_output = fixed.decode(next_tokens, fixed_slots)
        paged_output = paged.decode(next_tokens, paged_slots)
        torch.testing.assert_close(
            paged_output.logits,
            fixed_output.logits,
            atol=2e-3,
            rtol=2e-3,
        )


if __name__ == "__main__":
    unittest.main()
