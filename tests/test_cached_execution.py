from __future__ import annotations

import os
import sys
import unittest
from dataclasses import asdict
from pathlib import Path

import torch

from nanoinfer.baseline import run_minimind_cached_baseline

MINIMIND_ROOT_VALUE = os.environ.get("MINIMINDLAB_ROOT")
if MINIMIND_ROOT_VALUE is None:
    raise unittest.SkipTest("MINIMINDLAB_ROOT is not configured")
MINIMIND_ROOT = Path(MINIMIND_ROOT_VALUE)
if not MINIMIND_ROOT.is_dir():
    raise unittest.SkipTest(
        "MINIMINDLAB_ROOT must point to the MiniMindLab project for integration tests"
    )
sys.path.insert(0, str(MINIMIND_ROOT))

from experiments.day01_tokenizer_and_shapes import TinyConfig
from experiments.day03_training_and_checkpoint import TinyDecoderLM


def run_case(
    device: str,
    dtype: str,
    backend: str,
    *,
    prompt: torch.Tensor | None = None,
    decode_steps: int = 3,
):
    torch.manual_seed(20260806)
    config = TinyConfig(
        vocab_size=32,
        hidden_size=16,
        num_heads=4,
        num_layers=2,
        intermediate_size=48,
        max_seq_len=8,
    )
    oracle = TinyDecoderLM(
        config,
        norm_eps=1e-6,
        dropout=0.0,
        rope_base=10_000.0,
        tie_embeddings=True,
    )
    if prompt is None:
        prompt = torch.tensor(
            [[1, 5, 9, 2], [1, 7, 7, 3]],
            dtype=torch.long,
        )
    return run_minimind_cached_baseline(
        oracle,
        minimind_config=asdict(config),
        model_options={
            "norm_eps": oracle.norm_eps,
            "dropout": oracle.dropout,
            "rope_base": oracle.rope_base,
            "tie_embeddings": oracle.tie_embeddings,
        },
        prompt_ids=prompt,
        decode_steps=decode_steps,
        device=device,
        dtype=dtype,
        attention_backend=backend,
    )


class CachedExecutionTest(unittest.TestCase):
    def test_decode_trusted_token_flag_must_be_bool(self) -> None:
        from nanoinfer.config import ModelConfig, RuntimeConfig
        from nanoinfer.executor import ReferenceExecutor
        from nanoinfer.model import NanoInferModel

        model_config = ModelConfig(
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
            max_batch_size=1,
            max_sequence_length=8,
            cache_capacity_tokens=8,
        )
        executor = ReferenceExecutor(NanoInferModel(model_config), runtime)
        slots = executor.lease_slots(1)
        executor.prefill(torch.tensor([[1, 2]]), slots)
        with self.assertRaisesRegex(TypeError, "trusted_token_ids"):
            executor.decode(
                torch.tensor([[3]]),
                slots,
                trusted_token_ids=1,
            )

    def assert_result(self, result) -> None:
        self.assertTrue(result.load_report.ok)
        self.assertTrue(all(report.passed for report in result.comparisons))
        self.assertEqual(result.cache_lengths, ((4, 4), (5, 5), (6, 6), (7, 7)))
        self.assertTrue(result.slots_released_and_reusable)

    def test_cpu_float32_eager_matches_full_prefix_each_step(self) -> None:
        self.assert_result(run_case("cpu", "float32", "eager"))

    def test_cpu_float32_sdpa_matches_full_prefix_each_step(self) -> None:
        self.assert_result(run_case("cpu", "float32", "sdpa"))

    def test_different_prompt_lengths_match_full_prefix(self) -> None:
        for prompt, decode_steps in (
            (torch.tensor([[0]], dtype=torch.long), 3),
            (torch.tensor([[1, 31, 2]], dtype=torch.long), 3),
            (torch.tensor([[1, 4, 8, 12, 16]], dtype=torch.long), 2),
        ):
            with self.subTest(prompt_length=prompt.shape[1]):
                result = run_case(
                    "cpu",
                    "float32",
                    "eager",
                    prompt=prompt,
                    decode_steps=decode_steps,
                )
                self.assertTrue(
                    all(report.passed for report in result.comparisons)
                )
                expected_lengths = tuple(
                    (prompt.shape[1] + step,)
                    for step in range(decode_steps + 1)
                )
                self.assertEqual(result.cache_lengths, expected_lengths)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_float32_eager_matches_full_prefix_each_step(self) -> None:
        self.assert_result(run_case("cuda:0", "float32", "eager"))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_float16_eager_matches_full_prefix_each_step(self) -> None:
        self.assert_result(run_case("cuda:0", "float16", "eager"))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_float16_sdpa_matches_full_prefix_each_step(self) -> None:
        self.assert_result(run_case("cuda:0", "float16", "sdpa"))


if __name__ == "__main__":
    unittest.main()
