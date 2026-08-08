from __future__ import annotations

import os
import sys
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest import mock

import torch

from nanoinfer.config import ModelConfig, RuntimeConfig
from nanoinfer.executor import CachedForwardOutput, ReferenceExecutor
from nanoinfer.generation import (
    FinishReason,
    GenerationConfig,
    greedy_generate,
)
from nanoinfer.model import NanoInferModel
from nanoinfer.weights import load_minimind_weights_strict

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
from experiments.day04_generation import greedy_generate_full_prefix


def build_pair(
    *,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    batch_size: int = 2,
) -> tuple[TinyDecoderLM, ReferenceExecutor]:
    torch.manual_seed(20260806)
    tiny_config = TinyConfig(
        vocab_size=32,
        hidden_size=16,
        num_heads=4,
        num_layers=2,
        intermediate_size=48,
        max_seq_len=8,
    )
    oracle = TinyDecoderLM(
        tiny_config,
        norm_eps=1e-6,
        dropout=0.0,
        rope_base=10_000.0,
        tie_embeddings=True,
    ).eval().to(device=device, dtype=dtype)
    config = ModelConfig.from_minimind(
        asdict(tiny_config),
        {
            "norm_eps": oracle.norm_eps,
            "dropout": oracle.dropout,
            "rope_base": oracle.rope_base,
            "tie_embeddings": oracle.tie_embeddings,
        },
    )
    runtime = RuntimeConfig(
        device=device,
        dtype="float16" if dtype == torch.float16 else "float32",
        max_batch_size=batch_size,
        max_sequence_length=8,
        cache_capacity_tokens=batch_size * 8,
        attention_backend="eager",
    )
    candidate = NanoInferModel(config).eval().to(device=device, dtype=dtype)
    load_minimind_weights_strict(candidate, oracle.state_dict())
    return oracle, ReferenceExecutor(candidate, runtime)


class GreedyGenerationTest(unittest.TestCase):
    def assert_slots_reusable(self, executor: ReferenceExecutor, count: int) -> None:
        slots = executor.lease_slots(count)
        self.assertEqual(executor.cache.snapshot(slots).lengths, (0,) * count)
        executor.release_slots(slots)

    def test_length_limited_generation_matches_full_prefix_oracle(self) -> None:
        oracle, executor = build_pair()
        prompt = torch.tensor([[1, 5, 9, 2], [1, 7, 7, 3]], dtype=torch.long)
        expected = greedy_generate_full_prefix(
            oracle,
            prompt,
            max_new_tokens=3,
            attention_implementation="eager",
        )
        actual = greedy_generate(
            executor,
            prompt,
            GenerationConfig(max_new_tokens=3),
        )
        torch.testing.assert_close(actual.sequences, expected.sequences)
        torch.testing.assert_close(actual.sequence_lengths, expected.sequence_lengths)
        self.assertEqual(actual.steps_executed, expected.steps_executed)
        self.assertEqual(
            actual.finish_reasons,
            (FinishReason.LENGTH, FinishReason.LENGTH),
        )
        self.assertEqual(actual.cache_lengths, ((4, 4), (5, 5), (6, 6)))
        self.assert_slots_reusable(executor, 2)

    def test_mixed_batch_with_prompt_eos_matches_oracle_padding(self) -> None:
        oracle, executor = build_pair()
        prompt = torch.tensor([[1, 5, 9, 2], [1, 7, 7, 3]], dtype=torch.long)
        expected = greedy_generate_full_prefix(
            oracle,
            prompt,
            max_new_tokens=3,
            eos_token_id=2,
            pad_token_id=0,
            attention_implementation="eager",
        )
        actual = greedy_generate(
            executor,
            prompt,
            GenerationConfig(
                max_new_tokens=3,
                eos_token_id=2,
                pad_token_id=0,
            ),
        )
        torch.testing.assert_close(actual.sequences, expected.sequences)
        torch.testing.assert_close(actual.sequence_lengths, expected.sequence_lengths)
        self.assertEqual(
            actual.finish_reasons,
            (FinishReason.EOS, FinishReason.LENGTH),
        )
        self.assert_slots_reusable(executor, 2)

    def test_newly_generated_eos_finishes_without_decode(self) -> None:
        _, executor = build_pair(batch_size=1)
        prompt = torch.tensor([[1, 5, 9, 3]], dtype=torch.long)
        original_prefill = executor.prefill

        def force_eos(input_ids, slot_ids):
            output = original_prefill(input_ids, slot_ids)
            forced = torch.full_like(output.last_logits, -100.0)
            forced[:, 2] = 100.0
            return CachedForwardOutput(output.logits, forced, output.cache)

        with mock.patch.object(executor, "prefill", side_effect=force_eos):
            result = greedy_generate(
                executor,
                prompt,
                GenerationConfig(
                    max_new_tokens=3,
                    eos_token_id=2,
                    pad_token_id=0,
                ),
            )
        self.assertEqual(result.sequences.tolist(), [[1, 5, 9, 3, 2]])
        self.assertEqual(result.sequence_lengths.tolist(), [5])
        self.assertEqual(result.finish_reasons, (FinishReason.EOS,))
        self.assertEqual(result.steps_executed, 1)
        self.assert_slots_reusable(executor, 1)

    def test_zero_budget_returns_prompt_without_leasing(self) -> None:
        _, executor = build_pair(batch_size=1)
        prompt = torch.tensor([[1, 2]], dtype=torch.long)
        result = greedy_generate(
            executor,
            prompt,
            GenerationConfig(max_new_tokens=0),
        )
        torch.testing.assert_close(result.sequences, prompt)
        self.assertEqual(result.steps_executed, 0)
        self.assertEqual(result.cache_lengths, ())
        self.assert_slots_reusable(executor, 1)

    def test_budget_over_capacity_fails_before_leasing(self) -> None:
        _, executor = build_pair(batch_size=1)
        prompt = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "exceeds runtime capacity"):
            greedy_generate(
                executor,
                prompt,
                GenerationConfig(max_new_tokens=3),
            )
        self.assert_slots_reusable(executor, 1)

    def test_decode_exception_still_releases_slots(self) -> None:
        _, executor = build_pair(batch_size=1)
        prompt = torch.tensor([[1, 5, 9, 2]], dtype=torch.long)
        with mock.patch.object(
            executor,
            "decode",
            side_effect=RuntimeError("injected decode failure"),
        ), self.assertRaisesRegex(RuntimeError, "injected"):
            greedy_generate(
                executor,
                prompt,
                GenerationConfig(max_new_tokens=3),
            )
        self.assert_slots_reusable(executor, 1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_float16_generation_matches_full_prefix_oracle(self) -> None:
        oracle, executor = build_pair(
            device="cuda:0",
            dtype=torch.float16,
        )
        prompt = torch.tensor(
            [[1, 5, 9, 2], [1, 7, 7, 3]],
            device="cuda:0",
            dtype=torch.long,
        )
        expected = greedy_generate_full_prefix(
            oracle,
            prompt,
            max_new_tokens=3,
            attention_implementation="eager",
        )
        actual = greedy_generate(
            executor,
            prompt,
            GenerationConfig(max_new_tokens=3),
        )
        torch.testing.assert_close(actual.sequences, expected.sequences)
        torch.testing.assert_close(actual.sequence_lengths, expected.sequence_lengths)
        self.assert_slots_reusable(executor, 2)


if __name__ == "__main__":
    unittest.main()
