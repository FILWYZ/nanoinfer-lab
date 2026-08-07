from __future__ import annotations

import unittest

import torch

from nanoinfer.cache import KVCacheStorage
from nanoinfer.config import ModelConfig, RuntimeConfig


def configs() -> tuple[ModelConfig, RuntimeConfig]:
    model = ModelConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=8,
    )
    runtime = RuntimeConfig(
        device="cpu",
        dtype="float32",
        max_batch_size=2,
        max_sequence_length=8,
        cache_capacity_tokens=16,
    )
    return model, runtime


class KVCacheStorageTest(unittest.TestCase):
    def setUp(self) -> None:
        model, runtime = configs()
        self.cache = KVCacheStorage(
            model,
            runtime,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )

    def test_layout_and_slot_reuse(self) -> None:
        self.assertEqual(tuple(self.cache.keys.shape), (2, 2, 4, 8, 4))
        slots = self.cache.lease(2)
        self.assertEqual(slots, (0, 1))
        self.cache.release(slots)
        reused = self.cache.lease(2)
        self.assertEqual(reused, slots)
        self.assertEqual(self.cache.snapshot(reused).lengths, (0, 0))

    def test_append_is_visible_to_read_and_updates_length_once(self) -> None:
        slots = self.cache.lease(2)
        layer_keys = [torch.randn(2, 4, 3, 4) for _ in range(2)]
        layer_values = [torch.randn(2, 4, 3, 4) for _ in range(2)]
        snapshot = self.cache.append_all_layers(
            slots,
            expected_start=0,
            layer_keys=layer_keys,
            layer_values=layer_values,
        )
        self.assertEqual(snapshot.lengths, (3, 3))
        for layer_index in range(2):
            keys, values = self.cache.read_layer(layer_index, slots)
            torch.testing.assert_close(keys, layer_keys[layer_index])
            torch.testing.assert_close(values, layer_values[layer_index])

    def test_contiguous_slot_read_is_a_zero_copy_view(self) -> None:
        slots = self.cache.lease(2)
        layer_keys = [torch.randn(2, 4, 3, 4) for _ in range(2)]
        layer_values = [torch.randn(2, 4, 3, 4) for _ in range(2)]
        self.cache.append_all_layers(
            slots,
            expected_start=0,
            layer_keys=layer_keys,
            layer_values=layer_values,
        )
        keys, values = self.cache.read_layer(0, slots)
        self.assertEqual(
            keys.untyped_storage().data_ptr(),
            self.cache.keys.untyped_storage().data_ptr(),
        )
        self.assertEqual(
            values.untyped_storage().data_ptr(),
            self.cache.values.untyped_storage().data_ptr(),
        )
        replacement = torch.tensor(123.0)
        keys[0, 0, 0, 0] = replacement
        self.assertEqual(self.cache.keys[0, 0, 0, 0, 0], replacement)

    def test_contiguous_slot_indices_reuse_device_storage(self) -> None:
        slots = self.cache.lease(2)
        indices = self.cache.slot_index_tensor(slots)
        self.assertEqual(tuple(indices.tolist()), slots)
        self.assertEqual(
            indices.untyped_storage().data_ptr(),
            self.cache._slot_indices.untyped_storage().data_ptr(),
        )

    def test_position_tensor_reuses_device_storage(self) -> None:
        positions = self.cache.position_tensor(start=2, length=3, batch_size=2)
        self.assertEqual(positions.tolist(), [[2, 3, 4], [2, 3, 4]])
        self.assertEqual(
            positions.untyped_storage().data_ptr(),
            self.cache._position_indices.untyped_storage().data_ptr(),
        )
        with self.assertRaisesRegex(ValueError, "capacity"):
            self.cache.position_tensor(start=7, length=2, batch_size=1)

    def test_noncontiguous_slot_read_gathers_only_logical_prefix(self) -> None:
        model, _ = configs()
        runtime = RuntimeConfig(
            device="cpu",
            dtype="float32",
            max_batch_size=3,
            max_sequence_length=8,
            cache_capacity_tokens=24,
        )
        cache = KVCacheStorage(
            model,
            runtime,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        leased = cache.lease(3)
        cache.release((leased[1],))
        slots = (leased[0], leased[2])
        layer_keys = [torch.randn(2, 4, 3, 4) for _ in range(2)]
        layer_values = [torch.randn(2, 4, 3, 4) for _ in range(2)]
        cache.append_all_layers(
            slots,
            expected_start=0,
            layer_keys=layer_keys,
            layer_values=layer_values,
        )
        keys, values = cache.read_layer(1, slots)
        self.assertEqual(tuple(keys.shape), (2, 4, 3, 4))
        torch.testing.assert_close(keys, layer_keys[1])
        torch.testing.assert_close(values, layer_values[1])
        self.assertNotEqual(
            keys.untyped_storage().data_ptr(),
            cache.keys.untyped_storage().data_ptr(),
        )

    def test_capacity_failure_does_not_change_logical_length(self) -> None:
        slots = self.cache.lease(1)
        oversized = [torch.randn(1, 4, 9, 4) for _ in range(2)]
        with self.assertRaisesRegex(RuntimeError, "capacity"):
            self.cache.append_all_layers(
                slots,
                expected_start=0,
                layer_keys=oversized,
                layer_values=oversized,
            )
        self.assertEqual(self.cache.snapshot(slots).lengths, (0,))

    def test_staged_layer_is_readable_before_atomic_length_commit(self) -> None:
        slots = self.cache.lease(2)
        keys = torch.randn(2, 4, 3, 4)
        values = torch.randn(2, 4, 3, 4)
        staged_keys, staged_values = self.cache.stage_layer(
            0,
            slots,
            expected_start=0,
            keys=keys,
            values=values,
        )
        torch.testing.assert_close(staged_keys, keys)
        torch.testing.assert_close(staged_values, values)
        self.assertEqual(self.cache.snapshot(slots).lengths, (0, 0))
        snapshot = self.cache.commit_append(
            slots,
            expected_start=0,
            append_length=3,
        )
        self.assertEqual(snapshot.lengths, (3, 3))

    def test_uncommitted_physical_write_is_logically_invisible(self) -> None:
        slots = self.cache.lease(1)
        keys = torch.randn(1, 4, 2, 4)
        values = torch.randn(1, 4, 2, 4)
        self.cache.stage_layer(
            0,
            slots,
            expected_start=0,
            keys=keys,
            values=values,
        )
        visible_keys, visible_values = self.cache.read_layer(0, slots)
        self.assertEqual(tuple(visible_keys.shape), (1, 4, 0, 4))
        self.assertEqual(tuple(visible_values.shape), (1, 4, 0, 4))
        self.assertEqual(self.cache.snapshot(slots).lengths, (0,))

    def test_released_slot_cannot_be_read(self) -> None:
        slots = self.cache.lease(1)
        self.cache.release(slots)
        with self.assertRaisesRegex(RuntimeError, "not leased"):
            self.cache.read_layer(0, slots)


if __name__ == "__main__":
    unittest.main()
