#!/usr/bin/env python3
"""Benchmark full-prefix and cached NanoInfer generation paths."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("float32", "float16"), default="float16")
    parser.add_argument(
        "--attention-backend",
        choices=("eager", "sdpa"),
        default="sdpa",
    )
    parser.add_argument("--vocab-size", type=int, default=6400)
    parser.add_argument("--hidden-size", type=int, default=512)
    parser.add_argument("--intermediate-size", type=int, default=1408)
    parser.add_argument("--num-layers", type=int, default=8)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--max-sequence-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--prompt-length", type=int, default=128)
    parser.add_argument("--output-tokens", type=int, default=32)
    parser.add_argument("--warmup-runs", type=int, default=3)
    parser.add_argument("--measured-runs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260806)
    parser.add_argument(
        "--strict-decode-validation",
        action="store_true",
        help="read CUDA token values back on every Decode instead of trusting argmax",
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import torch

    from nanoinfer.baseline import torch_dtype_from_name
    from nanoinfer.benchmark import BenchmarkWorkload, benchmark_execution
    from nanoinfer.config import ModelConfig, NanoInferConfig, RuntimeConfig
    from nanoinfer.executor import ReferenceExecutor
    from nanoinfer.model import (
        NanoInferModel,
        cached_sdpa_mask_fast_path_enabled,
        deferred_residual_enabled,
    )
    from nanoinfer.ops import (
        add_rmsnorm_cuda_enabled,
        cuda_extension_available,
        rmsnorm_cuda_enabled,
        swiglu_cuda_enabled,
    )

    torch.manual_seed(args.seed)
    model_config = ModelConfig(
        vocab_size=args.vocab_size,
        hidden_size=args.hidden_size,
        intermediate_size=args.intermediate_size,
        num_hidden_layers=args.num_layers,
        num_attention_heads=args.num_heads,
        num_key_value_heads=args.num_heads,
        max_position_embeddings=args.max_sequence_length,
        rope_theta=10_000.0,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
        dropout=0.0,
    )
    runtime = RuntimeConfig(
        device=args.device,
        dtype=args.dtype,
        max_batch_size=args.batch_size,
        max_sequence_length=args.max_sequence_length,
        cache_capacity_tokens=args.batch_size * args.max_sequence_length,
        attention_backend=args.attention_backend,
    )
    config = NanoInferConfig(model_config, runtime)
    config.validate_for_startup()
    config.validate_environment()

    device = torch.device(args.device)
    dtype = torch_dtype_from_name(args.dtype)
    model = NanoInferModel(model_config).eval().to(device=device, dtype=dtype)
    executor = ReferenceExecutor(model, runtime)
    static_allocated_bytes = (
        torch.cuda.memory_allocated(device) if device.type == "cuda" else 0
    )
    workload = BenchmarkWorkload(
        batch_size=args.batch_size,
        prompt_length=args.prompt_length,
        output_tokens=args.output_tokens,
        warmup_runs=args.warmup_runs,
        measured_runs=args.measured_runs,
    )
    generator = torch.Generator(device=device).manual_seed(args.seed)
    prompt_ids = torch.randint(
        0,
        model_config.vocab_size,
        (workload.batch_size, workload.prompt_length),
        generator=generator,
        device=device,
        dtype=torch.long,
    )

    cached = benchmark_execution(
        executor,
        prompt_ids,
        workload,
        path="cached",
        trusted_decode_tokens=not args.strict_decode_validation,
    )
    full_prefix = benchmark_execution(
        executor,
        prompt_ids,
        workload,
        path="full_prefix",
    )
    result = {
        "measurement_contract": {
            "timing": "synchronized host wall-clock around each token iteration",
            "ttft": "prefill/full-prefix forward plus first greedy argmax",
            "tpot": "one later forward/decode plus greedy argmax",
            "throughput": "batch_size * output_tokens / generation wall time",
            "memory": (
                "static allocated bytes after model/cache initialization plus "
                "per-run peak transient bytes above that baseline"
            ),
            "workload": "synthetic token IDs; deterministic seed; no tokenizer/network",
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "device_name": (
                torch.cuda.get_device_name(device) if device.type == "cuda" else None
            ),
            "static_allocated_bytes": static_allocated_bytes,
            "nanoinfer_cuda_extension": cuda_extension_available(),
            "nanoinfer_fused_rmsnorm": rmsnorm_cuda_enabled(),
            "nanoinfer_fused_swiglu": swiglu_cuda_enabled(),
            "nanoinfer_fused_add_rmsnorm": add_rmsnorm_cuda_enabled(),
            "nanoinfer_deferred_residual": deferred_residual_enabled(),
            "nanoinfer_cached_sdpa_mask_fast_path": (
                cached_sdpa_mask_fast_path_enabled()
            ),
        },
        "config": {
            "model": asdict(model_config),
            "runtime": asdict(runtime),
            "workload": asdict(workload),
            "seed": args.seed,
            "decode_token_validation": (
                "strict" if args.strict_decode_validation else "trusted_internal"
            ),
        },
        "results": {
            "cached": cached.to_dict(),
            "full_prefix": full_prefix.to_dict(),
        },
    }
    serialized = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output is not None:
        output = args.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
