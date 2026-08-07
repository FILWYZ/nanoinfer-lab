from __future__ import annotations

import unittest

import torch

from nanoinfer.ops import (
    add_rmsnorm,
    add_rmsnorm_reference,
    cuda_extension_available,
    rmsnorm,
    rmsnorm_reference,
    rope_kv_append,
    rope_kv_append_reference,
    swiglu,
    swiglu_reference,
)
from nanoinfer.rope import apply_rope, build_rope_cache


class RopeKVAppendReferenceTest(unittest.TestCase):
    def test_rotates_q_and_k_but_appends_unrotated_v(self) -> None:
        torch.manual_seed(20260806)
        queries = torch.randn(2, 4, 3, 4)
        keys = torch.randn(2, 4, 3, 4)
        values = torch.randn(2, 4, 3, 4)
        cos_cache, sin_cache = build_rope_cache(8, 4, 10_000.0)
        positions = torch.tensor([[2, 3, 4], [2, 3, 4]])
        key_cache = torch.full((3, 4, 8, 4), float("nan"))
        value_cache = torch.full((3, 4, 8, 4), float("nan"))

        expected_queries, expected_keys = apply_rope(
            queries,
            keys,
            cos_cache,
            sin_cache,
            positions,
        )
        actual_queries = rope_kv_append_reference(
            queries,
            keys,
            values,
            cos_cache,
            sin_cache,
            positions,
            key_cache,
            value_cache,
            (0, 1),
            start=2,
        )
        torch.testing.assert_close(actual_queries, expected_queries)
        torch.testing.assert_close(key_cache[:2, :, 2:5, :], expected_keys)
        torch.testing.assert_close(value_cache[:2, :, 2:5, :], values)
        self.assertTrue(torch.isnan(key_cache[2]).all())
        self.assertTrue(torch.isnan(key_cache[:2, :, :2, :]).all())

    def test_noncontiguous_slots_write_only_their_targets(self) -> None:
        queries = torch.randn(2, 2, 1, 4)
        keys = torch.randn_like(queries)
        values = torch.randn_like(queries)
        cos_cache, sin_cache = build_rope_cache(4, 4, 10_000.0)
        positions = torch.tensor([[0], [0]])
        key_cache = torch.full((3, 2, 4, 4), float("nan"))
        value_cache = torch.full_like(key_cache, float("nan"))
        rope_kv_append_reference(
            queries,
            keys,
            values,
            cos_cache,
            sin_cache,
            positions,
            key_cache,
            value_cache,
            (0, 2),
            start=0,
        )
        self.assertFalse(torch.isnan(key_cache[0, :, 0, :]).any())
        self.assertTrue(torch.isnan(key_cache[1]).all())
        self.assertFalse(torch.isnan(key_cache[2, :, 0, :]).any())

    def test_rejects_position_contract_mismatch_before_writing(self) -> None:
        queries = torch.randn(1, 2, 1, 4)
        keys = torch.randn_like(queries)
        values = torch.randn_like(queries)
        cos_cache, sin_cache = build_rope_cache(4, 4, 10_000.0)
        key_cache = torch.zeros(1, 2, 4, 4)
        value_cache = torch.zeros_like(key_cache)
        with self.assertRaisesRegex(ValueError, "consecutive"):
            rope_kv_append_reference(
                queries,
                keys,
                values,
                cos_cache,
                sin_cache,
                torch.tensor([[2]]),
                key_cache,
                value_cache,
                (0,),
                start=1,
            )
        self.assertEqual(torch.count_nonzero(key_cache), 0)
        self.assertEqual(torch.count_nonzero(value_cache), 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_dispatch_matches_reference_on_cuda_fp16(self) -> None:
        self.assertTrue(cuda_extension_available())
        torch.manual_seed(20260806)
        device = torch.device("cuda:0")
        queries = torch.randn(2, 4, 3, 8, device=device, dtype=torch.float16)
        keys = torch.randn_like(queries)
        values = torch.randn_like(queries)
        cos_cache, sin_cache = build_rope_cache(8, 8, 10_000.0)
        cos_cache = cos_cache.to(device)
        sin_cache = sin_cache.to(device)
        positions = torch.tensor([[2, 3, 4], [2, 3, 4]], device=device)
        expected_key_cache = torch.zeros(
            2,
            4,
            8,
            8,
            device=device,
            dtype=torch.float16,
        )
        expected_value_cache = torch.zeros_like(expected_key_cache)
        actual_key_cache = torch.zeros_like(expected_key_cache)
        actual_value_cache = torch.zeros_like(expected_key_cache)
        expected_queries = rope_kv_append_reference(
            queries,
            keys,
            values,
            cos_cache,
            sin_cache,
            positions,
            expected_key_cache,
            expected_value_cache,
            (0, 1),
            start=2,
        )
        actual_queries = rope_kv_append(
            queries,
            keys,
            values,
            cos_cache,
            sin_cache,
            positions,
            actual_key_cache,
            actual_value_cache,
            (0, 1),
            start=2,
        )
        torch.testing.assert_close(actual_queries, expected_queries)
        torch.testing.assert_close(actual_key_cache, expected_key_cache)
        torch.testing.assert_close(actual_value_cache, expected_value_cache)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_dispatch_accepts_model_cast_fp16_rope_cache(self) -> None:
        self.assertTrue(cuda_extension_available())
        device = torch.device("cuda:0")
        queries = torch.randn(1, 2, 2, 8, device=device, dtype=torch.float16)
        keys = torch.randn_like(queries)
        values = torch.randn_like(queries)
        cos_cache, sin_cache = build_rope_cache(8, 8, 10_000.0)
        cos_cache = cos_cache.to(device=device, dtype=torch.float16)
        sin_cache = sin_cache.to(device=device, dtype=torch.float16)
        positions = torch.tensor([[3, 4]], device=device)
        expected_key_cache = torch.zeros(
            1,
            2,
            8,
            8,
            device=device,
            dtype=torch.float16,
        )
        expected_value_cache = torch.zeros_like(expected_key_cache)
        actual_key_cache = torch.zeros_like(expected_key_cache)
        actual_value_cache = torch.zeros_like(expected_key_cache)
        expected_queries = rope_kv_append_reference(
            queries,
            keys,
            values,
            cos_cache,
            sin_cache,
            positions,
            expected_key_cache,
            expected_value_cache,
            (0,),
            start=3,
        )
        actual_queries = rope_kv_append(
            queries,
            keys,
            values,
            cos_cache,
            sin_cache,
            positions,
            actual_key_cache,
            actual_value_cache,
            (0,),
            start=3,
        )
        torch.testing.assert_close(actual_queries, expected_queries)
        torch.testing.assert_close(actual_key_cache, expected_key_cache)
        torch.testing.assert_close(actual_value_cache, expected_value_cache)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_dispatch_uses_current_cuda_stream(self) -> None:
        self.assertTrue(cuda_extension_available())
        device = torch.device("cuda:0")
        queries = torch.randn(1, 2, 1, 8, device=device, dtype=torch.float16)
        keys = torch.randn_like(queries)
        values = torch.randn_like(queries)
        cos_cache, sin_cache = build_rope_cache(4, 8, 10_000.0)
        cos_cache = cos_cache.to(device)
        sin_cache = sin_cache.to(device)
        positions = torch.tensor([[1]], device=device)
        key_cache = torch.zeros(1, 2, 4, 8, device=device, dtype=torch.float16)
        value_cache = torch.zeros_like(key_cache)
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            actual = rope_kv_append(
                queries,
                keys,
                values,
                cos_cache,
                sin_cache,
                positions,
                key_cache,
                value_cache,
                (0,),
                start=1,
            )
            completion = torch.cuda.Event()
            completion.record(stream)
        completion.synchronize()
        expected, expected_keys = apply_rope(
            queries,
            keys,
            cos_cache,
            sin_cache,
            positions,
        )
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(key_cache[0, :, 1:2, :], expected_keys[0])
        torch.testing.assert_close(value_cache[0, :, 1:2, :], values[0])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_dispatcher_schema_and_fake_tensor_with_opcheck(self) -> None:
        self.assertTrue(cuda_extension_available())
        device = torch.device("cuda:0")
        queries = torch.randn(1, 2, 1, 8, device=device, dtype=torch.float16)
        keys = torch.randn_like(queries)
        values = torch.randn_like(queries)
        cos_cache, sin_cache = build_rope_cache(4, 8, 10_000.0)
        cos_cache = cos_cache.to(device=device, dtype=torch.float16)
        sin_cache = sin_cache.to(device=device, dtype=torch.float16)
        positions = torch.tensor([[1]], device=device)
        key_cache = torch.zeros(1, 2, 4, 8, device=device, dtype=torch.float16)
        value_cache = torch.zeros_like(key_cache)
        slot_ids = torch.tensor([0], device=device)
        result = torch.library.opcheck(
            torch.ops.nanoinfer.rope_kv_append.default,
            (
                queries,
                keys,
                values,
                cos_cache,
                sin_cache,
                positions,
                key_cache,
                value_cache,
                slot_ids,
                1,
            ),
            test_utils=("test_schema", "test_faketensor"),
            raise_exception=True,
        )
        self.assertTrue(all(value == "SUCCESS" for value in result.values()))


class RMSNormOperatorTest(unittest.TestCase):
    def test_reference_matches_explicit_float32_formula(self) -> None:
        torch.manual_seed(20260806)
        inputs = torch.randn(2, 3, 16, dtype=torch.float16)
        weight = torch.randn(16, dtype=torch.float16)
        actual = rmsnorm_reference(inputs, weight, 1.0e-6)
        values = inputs.float()
        expected = (
            values
            * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + 1.0e-6)
            * weight.float()
        ).half()
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)

    def test_reference_rejects_invalid_contract(self) -> None:
        inputs = torch.randn(2, 8)
        with self.assertRaisesRegex(ValueError, "weight"):
            rmsnorm_reference(inputs, torch.ones(7), 1.0e-6)
        with self.assertRaisesRegex(ValueError, "eps"):
            rmsnorm_reference(inputs, torch.ones(8), 0.0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_dispatch_matches_reference_on_cuda_fp16(self) -> None:
        self.assertTrue(cuda_extension_available())
        torch.manual_seed(20260806)
        device = torch.device("cuda:0")
        for shape in ((1, 1, 512), (4, 1, 512), (1, 128, 512), (4, 17, 512)):
            with self.subTest(shape=shape):
                inputs = torch.randn(*shape, device=device, dtype=torch.float16)
                weight = torch.randn(512, device=device, dtype=torch.float16)
                expected = rmsnorm_reference(inputs, weight, 1.0e-6)
                actual = rmsnorm(inputs, weight, 1.0e-6)
                torch.testing.assert_close(actual, expected, rtol=2.0e-3, atol=2.0e-3)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_dispatch_handles_zero_inputs(self) -> None:
        self.assertTrue(cuda_extension_available())
        device = torch.device("cuda:0")
        inputs = torch.zeros(3, 1, 512, device=device, dtype=torch.float16)
        weight = torch.randn(512, device=device, dtype=torch.float16)
        actual = rmsnorm(inputs, weight, 1.0e-6)
        self.assertFalse(torch.isnan(actual).any())
        self.assertEqual(torch.count_nonzero(actual), 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_dispatch_uses_current_cuda_stream(self) -> None:
        self.assertTrue(cuda_extension_available())
        device = torch.device("cuda:0")
        inputs = torch.randn(4, 1, 512, device=device, dtype=torch.float16)
        weight = torch.randn(512, device=device, dtype=torch.float16)
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            actual = rmsnorm(inputs, weight, 1.0e-6)
            completion = torch.cuda.Event()
            completion.record(stream)
        completion.synchronize()
        expected = rmsnorm_reference(inputs, weight, 1.0e-6)
        torch.testing.assert_close(actual, expected, rtol=2.0e-3, atol=2.0e-3)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_dispatcher_schema_and_fake_tensor_with_opcheck(self) -> None:
        self.assertTrue(cuda_extension_available())
        device = torch.device("cuda:0")
        inputs = torch.randn(2, 1, 512, device=device, dtype=torch.float16)
        weight = torch.randn(512, device=device, dtype=torch.float16)
        result = torch.library.opcheck(
            torch.ops.nanoinfer.rmsnorm.default,
            (inputs, weight, 1.0e-6),
            test_utils=("test_schema", "test_faketensor"),
            raise_exception=True,
        )
        self.assertTrue(all(value == "SUCCESS" for value in result.values()))


class SwiGLUOperatorTest(unittest.TestCase):
    def test_reference_matches_model_formula(self) -> None:
        torch.manual_seed(20260806)
        gate = torch.randn(2, 3, 16)
        up = torch.randn_like(gate)
        torch.testing.assert_close(
            swiglu_reference(gate, up),
            torch.nn.functional.silu(gate) * up,
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_dispatch_matches_reference_for_packed_strides(self) -> None:
        self.assertTrue(cuda_extension_available())
        torch.manual_seed(20260806)
        device = torch.device("cuda:0")
        for batch, tokens, width in ((1, 1, 1408), (4, 1, 1408), (1, 128, 1408)):
            with self.subTest(shape=(batch, tokens, width)):
                packed = torch.randn(
                    batch,
                    tokens,
                    2 * width,
                    device=device,
                    dtype=torch.float16,
                )
                gate, up = packed.chunk(2, dim=-1)
                expected = swiglu_reference(gate, up)
                actual = swiglu(gate, up)
                torch.testing.assert_close(actual, expected, rtol=2.0e-3, atol=2.0e-3)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_dispatch_uses_current_cuda_stream(self) -> None:
        self.assertTrue(cuda_extension_available())
        device = torch.device("cuda:0")
        packed = torch.randn(4, 1, 2816, device=device, dtype=torch.float16)
        gate, up = packed.chunk(2, dim=-1)
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            actual = swiglu(gate, up)
            completion = torch.cuda.Event()
            completion.record(stream)
        completion.synchronize()
        expected = swiglu_reference(gate, up)
        torch.testing.assert_close(actual, expected, rtol=2.0e-3, atol=2.0e-3)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_dispatcher_schema_and_fake_tensor_with_opcheck(self) -> None:
        self.assertTrue(cuda_extension_available())
        device = torch.device("cuda:0")
        packed = torch.randn(2, 1, 2816, device=device, dtype=torch.float16)
        gate, up = packed.chunk(2, dim=-1)
        result = torch.library.opcheck(
            torch.ops.nanoinfer.swiglu.default,
            (gate, up),
            test_utils=("test_schema", "test_faketensor"),
            raise_exception=True,
        )
        self.assertTrue(all(value == "SUCCESS" for value in result.values()))


class AddRMSNormOperatorTest(unittest.TestCase):
    def test_reference_preserves_add_then_norm_order(self) -> None:
        torch.manual_seed(20260806)
        inputs = torch.randn(2, 3, 16, dtype=torch.float16)
        residual = torch.randn_like(inputs)
        weight = torch.randn(16, dtype=torch.float16)
        summed, normalized = add_rmsnorm_reference(
            inputs, residual, weight, 1.0e-6
        )
        expected_sum = inputs + residual
        torch.testing.assert_close(summed, expected_sum, rtol=0.0, atol=0.0)
        torch.testing.assert_close(
            normalized,
            rmsnorm_reference(expected_sum, weight, 1.0e-6),
            rtol=0.0,
            atol=0.0,
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_dispatch_matches_reference_on_cuda_fp16(self) -> None:
        self.assertTrue(cuda_extension_available())
        torch.manual_seed(20260806)
        device = torch.device("cuda:0")
        for shape in ((1, 1, 512), (4, 1, 512), (1, 128, 512)):
            with self.subTest(shape=shape):
                inputs = torch.randn(*shape, device=device, dtype=torch.float16)
                residual = torch.randn_like(inputs)
                weight = torch.randn(512, device=device, dtype=torch.float16)
                expected = add_rmsnorm_reference(inputs, residual, weight, 1.0e-6)
                actual = add_rmsnorm(inputs, residual, weight, 1.0e-6)
                torch.testing.assert_close(actual[0], expected[0], rtol=0.0, atol=0.0)
                torch.testing.assert_close(
                    actual[1], expected[1], rtol=2.0e-3, atol=2.0e-3
                )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_dispatch_uses_current_cuda_stream(self) -> None:
        self.assertTrue(cuda_extension_available())
        device = torch.device("cuda:0")
        inputs = torch.randn(4, 1, 512, device=device, dtype=torch.float16)
        residual = torch.randn_like(inputs)
        weight = torch.randn(512, device=device, dtype=torch.float16)
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            actual = add_rmsnorm(inputs, residual, weight, 1.0e-6)
            completion = torch.cuda.Event()
            completion.record(stream)
        completion.synchronize()
        expected = add_rmsnorm_reference(inputs, residual, weight, 1.0e-6)
        torch.testing.assert_close(actual[0], expected[0], rtol=0.0, atol=0.0)
        torch.testing.assert_close(actual[1], expected[1], rtol=2.0e-3, atol=2.0e-3)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_dispatcher_schema_and_fake_tensor_with_opcheck(self) -> None:
        self.assertTrue(cuda_extension_available())
        device = torch.device("cuda:0")
        inputs = torch.randn(2, 1, 512, device=device, dtype=torch.float16)
        residual = torch.randn_like(inputs)
        weight = torch.randn(512, device=device, dtype=torch.float16)
        result = torch.library.opcheck(
            torch.ops.nanoinfer.add_rmsnorm.default,
            (inputs, residual, weight, 1.0e-6),
            test_utils=("test_schema", "test_faketensor"),
            raise_exception=True,
        )
        self.assertTrue(all(value == "SUCCESS" for value in result.values()))


if __name__ == "__main__":
    unittest.main()
