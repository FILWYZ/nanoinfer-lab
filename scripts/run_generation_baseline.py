#!/usr/bin/env python3
"""Run cached greedy generation and compare with MiniMind full-prefix."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--minimind-root", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--dtype",
        choices=("float32", "float16"),
        default="float32",
    )
    parser.add_argument(
        "--attention-backend",
        choices=("eager", "sdpa"),
        default="eager",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    minimind_root = args.minimind_root.expanduser().resolve()
    if not minimind_root.is_dir():
        raise FileNotFoundError(f"MiniMindLab root does not exist: {minimind_root}")
    sys.path.insert(0, str(minimind_root))

    import torch

    from experiments.day01_tokenizer_and_shapes import TinyConfig
    from experiments.day03_training_and_checkpoint import TinyDecoderLM
    from experiments.day04_generation import greedy_generate_full_prefix
    from nanoinfer.config import ModelConfig, RuntimeConfig
    from nanoinfer.executor import ReferenceExecutor
    from nanoinfer.generation import GenerationConfig, greedy_generate
    from nanoinfer.model import NanoInferModel
    from nanoinfer.weights import load_minimind_weights_strict

    torch.manual_seed(20260806)
    tiny_config = TinyConfig(
        vocab_size=32,
        hidden_size=16,
        num_heads=4,
        num_layers=2,
        intermediate_size=48,
        max_seq_len=8,
    )
    target_dtype = torch.float16 if args.dtype == "float16" else torch.float32
    oracle = TinyDecoderLM(
        tiny_config,
        norm_eps=1e-6,
        dropout=0.0,
        rope_base=10_000.0,
        tie_embeddings=True,
    ).eval().to(device=args.device, dtype=target_dtype)
    model_config = ModelConfig.from_minimind(
        asdict(tiny_config),
        {
            "norm_eps": oracle.norm_eps,
            "dropout": oracle.dropout,
            "rope_base": oracle.rope_base,
            "tie_embeddings": oracle.tie_embeddings,
        },
    )
    runtime = RuntimeConfig(
        device=args.device,
        dtype=args.dtype,
        max_batch_size=2,
        max_sequence_length=8,
        cache_capacity_tokens=16,
        attention_backend=args.attention_backend,
    )
    candidate = NanoInferModel(model_config).eval().to(
        device=args.device,
        dtype=target_dtype,
    )
    load_report = load_minimind_weights_strict(candidate, oracle.state_dict())
    executor = ReferenceExecutor(candidate, runtime)
    prompt = torch.tensor(
        [[1, 5, 9, 2], [1, 7, 7, 3]],
        device=args.device,
        dtype=torch.long,
    )

    scenarios = []
    for name, eos_token_id, pad_token_id in (
        ("length", None, None),
        ("mixed_prompt_eos", 2, 0),
    ):
        expected = greedy_generate_full_prefix(
            oracle,
            prompt,
            max_new_tokens=3,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            attention_implementation=args.attention_backend,
        )
        actual = greedy_generate(
            executor,
            prompt,
            GenerationConfig(
                max_new_tokens=3,
                eos_token_id=eos_token_id,
                pad_token_id=pad_token_id,
            ),
        )
        sequence_match = bool(torch.equal(expected.sequences, actual.sequences))
        length_match = bool(
            torch.equal(expected.sequence_lengths, actual.sequence_lengths)
        )
        scenarios.append(
            {
                "name": name,
                "sequence_match": sequence_match,
                "length_match": length_match,
                "sequences": actual.sequences.cpu().tolist(),
                "sequence_lengths": actual.sequence_lengths.cpu().tolist(),
                "finish_reasons": [reason.value for reason in actual.finish_reasons],
                "steps_executed": actual.steps_executed,
                "cache_lengths": [list(item) for item in actual.cache_lengths],
            }
        )
        if not sequence_match or not length_match:
            raise AssertionError(f"generation scenario {name!r} diverged from oracle")

    output = {
        "environment": {
            "python": sys.version,
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "device_name": (
                torch.cuda.get_device_name(torch.device(args.device))
                if torch.device(args.device).type == "cuda"
                else None
            ),
        },
        "runtime": asdict(runtime),
        "load_report": load_report.to_dict(),
        "scenarios": scenarios,
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
