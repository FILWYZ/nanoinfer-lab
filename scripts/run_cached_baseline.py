#!/usr/bin/env python3
"""Run Prefill + Decode + contiguous KV cache against full-prefix oracle."""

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
    parser.add_argument("--decode-steps", type=int, default=3)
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
    from nanoinfer.baseline import run_minimind_cached_baseline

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
    )
    prompt_ids = torch.tensor(
        [[1, 5, 9, 2], [1, 7, 7, 3]],
        dtype=torch.long,
    )
    result = run_minimind_cached_baseline(
        oracle,
        minimind_config=asdict(tiny_config),
        model_options={
            "norm_eps": oracle.norm_eps,
            "dropout": oracle.dropout,
            "rope_base": oracle.rope_base,
            "tie_embeddings": oracle.tie_embeddings,
        },
        prompt_ids=prompt_ids,
        decode_steps=args.decode_steps,
        device=args.device,
        dtype=args.dtype,
        attention_backend=args.attention_backend,
    )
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
        "result": result.to_dict(),
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
