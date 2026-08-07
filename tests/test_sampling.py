from __future__ import annotations

import unittest
from unittest import mock

import torch

from nanoinfer.config import ModelConfig, RuntimeConfig
from nanoinfer.executor import CachedForwardOutput, ReferenceExecutor
from nanoinfer.generation import (
    FinishReason,
    GenerationConfig,
    greedy_generate,
    sample_next_tokens,
)
from nanoinfer.model import NanoInferModel


def build_executor() -> ReferenceExecutor:
    config = ModelConfig(
        vocab_size=8,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=8,
    )
    runtime = RuntimeConfig(
        device="cpu",
        dtype="float32",
        max_batch_size=1,
        max_sequence_length=8,
        cache_capacity_tokens=8,
        attention_backend="eager",
    )
    return ReferenceExecutor(NanoInferModel(config).eval(), runtime)


class SamplingPolicyTest(unittest.TestCase):
    def test_repetition_penalty_changes_greedy_choice(self) -> None:
        logits = torch.tensor([[10.0, 9.0, 8.0, -1.0]])
        sequences = torch.tensor([[0, 1]], dtype=torch.long)
        token = sample_next_tokens(
            logits,
            sequences,
            GenerationConfig(max_new_tokens=1, repetition_penalty=2.0),
        )
        self.assertEqual(token.tolist(), [2])

    def test_top_k_sampling_never_selects_filtered_tokens(self) -> None:
        logits = torch.tensor([[4.0, 3.0, 2.0, 1.0]])
        sequences = torch.tensor([[3]], dtype=torch.long)
        generator = torch.Generator().manual_seed(7)
        config = GenerationConfig(
            max_new_tokens=1,
            temperature=1.0,
            top_k=2,
        )
        selected = {
            int(
                sample_next_tokens(
                    logits,
                    sequences,
                    config,
                    generator=generator,
                ).item()
            )
            for _ in range(50)
        }
        self.assertTrue(selected <= {0, 1})

    def test_top_p_keeps_the_first_token_crossing_threshold(self) -> None:
        logits = torch.tensor([[10.0, 0.0, -1.0, -2.0]])
        sequences = torch.tensor([[3]], dtype=torch.long)
        token = sample_next_tokens(
            logits,
            sequences,
            GenerationConfig(
                max_new_tokens=1,
                temperature=1.0,
                top_p=0.5,
                seed=3,
            ),
            generator=torch.Generator().manual_seed(3),
        )
        self.assertEqual(token.tolist(), [0])

    def test_seeded_sampling_is_reproducible(self) -> None:
        logits = torch.tensor([[1.0, 1.0, 1.0, 1.0]])
        sequences = torch.tensor([[0]], dtype=torch.long)
        config = GenerationConfig(max_new_tokens=1, temperature=0.8, seed=29)
        first = sample_next_tokens(
            logits,
            sequences,
            config,
            generator=torch.Generator().manual_seed(29),
        )
        second = sample_next_tokens(
            logits,
            sequences,
            config,
            generator=torch.Generator().manual_seed(29),
        )
        torch.testing.assert_close(first, second)

    def test_top_k_requires_sampling_temperature(self) -> None:
        with self.assertRaisesRegex(ValueError, "require temperature"):
            GenerationConfig(max_new_tokens=1, top_k=2).validate(8)

    def test_stop_or_eos_requires_padding(self) -> None:
        with self.assertRaisesRegex(ValueError, "pad_token_id"):
            GenerationConfig(
                max_new_tokens=1,
                stop_token_sequences=((1, 2),),
            ).validate(8)


class SamplingGenerationTest(unittest.TestCase):
    def test_multi_token_stop_finishes_and_releases_cache(self) -> None:
        torch.manual_seed(31)
        executor = build_executor()
        original_prefill = executor.prefill
        original_decode = executor.decode

        def force_prefill(input_ids, slot_ids):
            output = original_prefill(input_ids, slot_ids)
            logits = torch.full_like(output.last_logits, -100.0)
            logits[:, 4] = 100.0
            return CachedForwardOutput(output.logits, logits, output.cache)

        def force_decode(next_token_ids, slot_ids, *, trusted_token_ids=False):
            output = original_decode(
                next_token_ids,
                slot_ids,
                trusted_token_ids=trusted_token_ids,
            )
            logits = torch.full_like(output.last_logits, -100.0)
            logits[:, 5] = 100.0
            return CachedForwardOutput(output.logits, logits, output.cache)

        with (
            mock.patch.object(executor, "prefill", side_effect=force_prefill),
            mock.patch.object(executor, "decode", side_effect=force_decode),
        ):
            result = greedy_generate(
                executor,
                torch.tensor([[1, 2]], dtype=torch.long),
                GenerationConfig(
                    max_new_tokens=3,
                    pad_token_id=0,
                    stop_token_sequences=((4, 5),),
                ),
            )
        self.assertEqual(result.sequences.tolist(), [[1, 2, 4, 5]])
        self.assertEqual(result.finish_reasons, (FinishReason.STOP,))
        self.assertEqual(result.steps_executed, 2)
        reused = executor.lease_slots(1)
        self.assertEqual(executor.cache.snapshot(reused).lengths, (0,))
        executor.release_slots(reused)

    def test_multiple_eos_ids_are_supported(self) -> None:
        executor = build_executor()
        original_prefill = executor.prefill

        def force_eos(input_ids, slot_ids):
            output = original_prefill(input_ids, slot_ids)
            logits = torch.full_like(output.last_logits, -100.0)
            logits[:, 3] = 100.0
            return CachedForwardOutput(output.logits, logits, output.cache)

        with mock.patch.object(executor, "prefill", side_effect=force_eos):
            result = greedy_generate(
                executor,
                torch.tensor([[1, 1]], dtype=torch.long),
                GenerationConfig(
                    max_new_tokens=2,
                    eos_token_ids=(2, 3),
                    pad_token_id=0,
                ),
            )
        self.assertEqual(result.finish_reasons, (FinishReason.EOS,))
        self.assertEqual(result.sequences.tolist(), [[1, 1, 3]])
        self.assertEqual(result.steps_executed, 1)


if __name__ == "__main__":
    unittest.main()
