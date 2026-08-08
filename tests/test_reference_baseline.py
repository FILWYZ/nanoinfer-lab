from __future__ import annotations

import os
import sys
import unittest
from dataclasses import asdict
from pathlib import Path

import torch

from nanoinfer.baseline import run_minimind_reference_baseline
from nanoinfer.comparison import compare_tensors
from nanoinfer.config import ModelConfig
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


def make_oracle() -> tuple[TinyDecoderLM, TinyConfig, torch.Tensor]:
    torch.manual_seed(20260806)
    config = TinyConfig(
        vocab_size=32,
        hidden_size=16,
        num_heads=4,
        num_layers=2,
        intermediate_size=48,
        max_seq_len=8,
    )
    model = TinyDecoderLM(
        config,
        norm_eps=1e-6,
        dropout=0.0,
        rope_base=10_000.0,
        tie_embeddings=True,
    )
    input_ids = torch.tensor([[1, 5, 9, 2], [1, 7, 7, 3]], dtype=torch.long)
    return model, config, input_ids


def run_case(device: str, dtype: str, backend: str):
    oracle, tiny_config, input_ids = make_oracle()
    return run_minimind_reference_baseline(
        oracle,
        minimind_config=asdict(tiny_config),
        model_options={
            "norm_eps": oracle.norm_eps,
            "dropout": oracle.dropout,
            "rope_base": oracle.rope_base,
            "tie_embeddings": oracle.tie_embeddings,
        },
        input_ids=input_ids,
        device=device,
        dtype=dtype,
        attention_backend=backend,
    )


class ReferenceBaselineTest(unittest.TestCase):
    def test_embedding_and_final_rmsnorm_match_directly(self) -> None:
        oracle, tiny_config, input_ids = make_oracle()
        config = ModelConfig.from_minimind(
            asdict(tiny_config),
            {
                "norm_eps": oracle.norm_eps,
                "dropout": oracle.dropout,
                "rope_base": oracle.rope_base,
                "tie_embeddings": oracle.tie_embeddings,
            },
        )
        candidate = NanoInferModel(config).eval()
        load_minimind_weights_strict(candidate, oracle.state_dict())
        with torch.inference_mode():
            oracle_embedding = oracle.token_embedding(input_ids)
            candidate_embedding = candidate.token_embedding(input_ids)
            embedding_report = compare_tensors(
                "embedding",
                oracle_embedding,
                candidate_embedding,
                atol=0.0,
                rtol=0.0,
            )
            oracle_norm = oracle.final_norm(oracle_embedding)
            candidate_norm = candidate.final_norm(candidate_embedding)
            norm_report = compare_tensors(
                "final_rmsnorm",
                oracle_norm,
                candidate_norm,
                atol=1e-6,
                rtol=1e-6,
            )
        self.assertTrue(embedding_report.passed)
        self.assertTrue(norm_report.passed)
        self.assertEqual(embedding_report.max_absolute_error, 0.0)
        self.assertEqual(norm_report.max_absolute_error, 0.0)

    def test_cpu_float32_eager_matches_minimind(self) -> None:
        result = run_case("cpu", "float32", "eager")
        self.assertTrue(result.load_report.ok)
        self.assertTrue(result.comparison.passed)
        self.assertEqual(result.oracle_next_tokens, result.candidate_next_tokens)

    def test_cpu_float32_sdpa_matches_minimind(self) -> None:
        result = run_case("cpu", "float32", "sdpa")
        self.assertTrue(result.comparison.passed)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_float32_eager_matches_minimind(self) -> None:
        result = run_case("cuda:0", "float32", "eager")
        self.assertTrue(result.comparison.passed)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_float16_eager_matches_minimind(self) -> None:
        result = run_case("cuda:0", "float16", "eager")
        self.assertTrue(result.comparison.passed)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_float16_sdpa_matches_minimind(self) -> None:
        result = run_case("cuda:0", "float16", "sdpa")
        self.assertTrue(result.comparison.passed)


if __name__ == "__main__":
    unittest.main()
