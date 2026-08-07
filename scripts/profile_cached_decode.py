#!/usr/bin/env python3
"""Capture a PyTorch CPU/CUDA profile of NanoInfer cached decode."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("float32", "float16"), default="float16")
    parser.add_argument("--attention-backend", choices=("eager", "sdpa"), default="sdpa")
    parser.add_argument("--vocab-size", type=int, default=6400)
    parser.add_argument("--hidden-size", type=int, default=512)
    parser.add_argument("--intermediate-size", type=int, default=1408)
    parser.add_argument("--num-layers", type=int, default=8)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--max-sequence-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--prompt-length", type=int, default=128)
    parser.add_argument("--profile-steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260806)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import torch

    from nanoinfer.baseline import torch_dtype_from_name
    from nanoinfer.config import ModelConfig, RuntimeConfig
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

    if torch.device(args.device).type != "cuda":
        raise ValueError("cached decode profiling requires a CUDA device")
    if args.prompt_length + args.profile_steps > args.max_sequence_length:
        raise ValueError("prompt plus profile steps exceeds max sequence length")

    torch.manual_seed(args.seed)
    model_config = ModelConfig(
        vocab_size=args.vocab_size,
        hidden_size=args.hidden_size,
        intermediate_size=args.intermediate_size,
        num_hidden_layers=args.num_layers,
        num_attention_heads=args.num_heads,
        num_key_value_heads=args.num_heads,
        max_position_embeddings=args.max_sequence_length,
    )
    runtime = RuntimeConfig(
        device=args.device,
        dtype=args.dtype,
        max_batch_size=args.batch_size,
        max_sequence_length=args.max_sequence_length,
        cache_capacity_tokens=args.batch_size * args.max_sequence_length,
        attention_backend=args.attention_backend,
    )
    model_config.validate_structure()
    runtime.validate_structure()
    device = torch.device(args.device)
    dtype = torch_dtype_from_name(args.dtype)
    model = NanoInferModel(model_config).eval().to(device=device, dtype=dtype)
    executor = ReferenceExecutor(model, runtime)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    prompt_ids = torch.randint(
        0,
        args.vocab_size,
        (args.batch_size, args.prompt_length),
        generator=generator,
        device=device,
    )
    slots = executor.lease_slots(args.batch_size)
    next_tokens = executor.prefill(prompt_ids, slots).last_logits.argmax(
        dim=-1,
        keepdim=True,
    )
    torch.cuda.synchronize(device)

    activities = [
        torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.CUDA,
    ]
    with torch.profiler.profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
    ) as profile:
        for _ in range(args.profile_steps):
            with torch.profiler.record_function("nanoinfer_decode_iteration"):
                next_tokens = executor.decode(
                    next_tokens,
                    slots,
                    trusted_token_ids=True,
                ).last_logits.argmax(dim=-1, keepdim=True)
    torch.cuda.synchronize(device)
    executor.release_slots(slots)

    trace_path = args.trace.expanduser().resolve()
    summary_path = args.summary.expanduser().resolve()
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    profile.export_chrome_trace(str(trace_path))

    events = profile.key_averages(group_by_input_shape=True)
    sorted_events = sorted(
        events,
        key=lambda event: float(getattr(event, "self_device_time_total", 0.0)),
        reverse=True,
    )
    rows = []
    for event in sorted_events[:40]:
        rows.append(
            {
                "name": event.key,
                "count": event.count,
                "input_shapes": event.input_shapes,
                "self_cpu_time_total_us": float(event.self_cpu_time_total),
                "cpu_time_total_us": float(event.cpu_time_total),
                "self_device_time_total_us": float(
                    getattr(event, "self_device_time_total", 0.0)
                ),
                "device_time_total_us": float(
                    getattr(event, "device_time_total", 0.0)
                ),
                "self_cpu_memory_usage": int(event.self_cpu_memory_usage),
                "self_device_memory_usage": int(
                    getattr(event, "self_device_memory_usage", 0)
                ),
                "device_memory_usage": int(
                    getattr(event, "device_memory_usage", 0)
                ),
            }
        )
    result = {
        "environment": {
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "device_name": torch.cuda.get_device_name(device),
            "nanoinfer_cuda_extension": cuda_extension_available(),
            "nanoinfer_fused_rmsnorm": rmsnorm_cuda_enabled(),
            "nanoinfer_fused_swiglu": swiglu_cuda_enabled(),
            "nanoinfer_fused_add_rmsnorm": add_rmsnorm_cuda_enabled(),
            "nanoinfer_deferred_residual": deferred_residual_enabled(),
            "nanoinfer_cached_sdpa_mask_fast_path": (
                cached_sdpa_mask_fast_path_enabled()
            ),
        },
        "workload": {
            "batch_size": args.batch_size,
            "prompt_length": args.prompt_length,
            "profile_steps": args.profile_steps,
            "dtype": args.dtype,
            "attention_backend": args.attention_backend,
        },
        "sort_key": "self_device_time_total_us",
        "top_events": rows,
    }
    summary_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(profile.key_averages().table(sort_by="self_cuda_time_total", row_limit=30))
    print(json.dumps({"trace": str(trace_path), "summary": str(summary_path)}, indent=2))


if __name__ == "__main__":
    main()
