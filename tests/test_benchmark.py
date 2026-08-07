from __future__ import annotations

import unittest

import torch

from nanoinfer.benchmark import BenchmarkWorkload, benchmark_execution, summarize
from nanoinfer.config import ModelConfig, RuntimeConfig
from nanoinfer.executor import ReferenceExecutor
from nanoinfer.model import NanoInferModel


def build_executor() -> ReferenceExecutor:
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
        max_batch_size=2,
        max_sequence_length=8,
        cache_capacity_tokens=16,
        attention_backend="eager",
    )
    return ReferenceExecutor(NanoInferModel(model_config), runtime)


class BenchmarkTest(unittest.TestCase):
    def test_summary_uses_linear_percentile(self) -> None:
        result = summarize((1.0, 2.0, 3.0, 4.0))
        self.assertEqual(result.count, 4)
        self.assertEqual(result.p50, 2.5)
        self.assertAlmostEqual(result.p95, 3.85)

    def test_cached_benchmark_retains_raw_samples_and_releases_slots(self) -> None:
        executor = build_executor()
        workload = BenchmarkWorkload(2, 4, 3, 1, 2)
        prompts = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])
        result = benchmark_execution(executor, prompts, workload, path="cached")
        self.assertEqual(len(result.ttft_ms), 2)
        self.assertEqual(len(result.tpot_ms), 4)
        self.assertEqual(len(result.generation_ms), 2)
        self.assertTrue(all(value > 0 for value in result.tokens_per_second))
        self.assertEqual(executor.lease_slots(2), (0, 1))

    def test_full_prefix_benchmark_uses_same_metric_contract(self) -> None:
        executor = build_executor()
        workload = BenchmarkWorkload(1, 3, 2, 0, 1)
        prompts = torch.tensor([[1, 2, 3]])
        result = benchmark_execution(
            executor,
            prompts,
            workload,
            path="full_prefix",
        )
        self.assertEqual(len(result.ttft_ms), 1)
        self.assertEqual(len(result.tpot_ms), 1)
        self.assertEqual(result.peak_transient_memory_bytes, (0,))

    def test_workload_rejects_capacity_overflow(self) -> None:
        executor = build_executor()
        workload = BenchmarkWorkload(1, 7, 3, 0, 1)
        with self.assertRaisesRegex(ValueError, "prompt plus output"):
            benchmark_execution(
                executor,
                torch.tensor([[1, 2, 3, 4, 5, 6, 7]]),
                workload,
                path="cached",
            )


if __name__ == "__main__":
    unittest.main()
