#!/usr/bin/env python3
"""Validate Paged KV correctness, capacity behavior, and baseline overhead."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--dtype", choices=("float32", "float16", "bfloat16"), default="float16"
    )
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import torch

    from nanoinfer.baseline import torch_dtype_from_name
    from nanoinfer.config import ModelConfig, RuntimeConfig
    from nanoinfer.executor import ReferenceExecutor
    from nanoinfer.model import NanoInferModel

    if args.repeats <= 0 or args.warmup < 0:
        raise ValueError("repeats must be positive and warmup non-negative")
    device = torch.device(args.device)
    dtype = torch_dtype_from_name(args.dtype)
    torch.manual_seed(20260808)

    model_config = ModelConfig(
        vocab_size=2048,
        hidden_size=256,
        intermediate_size=768,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    common_runtime = {
        "device": args.device,
        "dtype": args.dtype,
        "max_batch_size": 8,
        "max_sequence_length": 256,
        "attention_backend": "sdpa",
        "kv_block_size": 16,
    }
    fixed_runtime = RuntimeConfig(
        **common_runtime,
        cache_capacity_tokens=8 * 256,
        cache_backend="fixed",
    )
    paged_runtime = RuntimeConfig(
        **common_runtime,
        cache_capacity_tokens=512,
        cache_backend="paged",
    )
    fixed_runtime.validate_structure()
    paged_runtime.validate_structure()

    model = NanoInferModel(model_config).eval().to(device=device, dtype=dtype)
    generator = torch.Generator(device=device).manual_seed(20260808)

    fixed = ReferenceExecutor(model, fixed_runtime)
    paged = ReferenceExecutor(model, paged_runtime)
    fixed_slots = fixed.lease_slots(1)
    paged_slots = paged.lease_slots(1)
    prompt = torch.randint(
        0,
        model_config.vocab_size,
        (1, 15),
        generator=generator,
        device=device,
    )
    fixed_output = fixed.prefill(prompt, fixed_slots)
    paged_output = paged.prefill(prompt, paged_slots)
    max_abs_diffs = [
        float((fixed_output.logits - paged_output.logits).abs().max().item())
    ]
    for _ in range(2):
        next_token = fixed_output.last_logits.argmax(dim=-1, keepdim=True)
        fixed_output = fixed.decode(next_token, fixed_slots, trusted_token_ids=True)
        paged_output = paged.decode(next_token, paged_slots, trusted_token_ids=True)
        max_abs_diffs.append(
            float((fixed_output.logits - paged_output.logits).abs().max().item())
        )
    fixed.release_slots(fixed_slots)
    paged.release_slots(paged_slots)

    def measure(runtime: RuntimeConfig) -> dict[str, float]:
        executor = ReferenceExecutor(model, runtime)
        ttft_samples: list[float] = []
        tpot_samples: list[float] = []
        run_count = args.warmup + args.repeats
        for repeat_index in range(run_count):
            slots = executor.lease_slots(1)
            test_prompt = torch.randint(
                0,
                model_config.vocab_size,
                (1, 64),
                generator=generator,
                device=device,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            output = executor.prefill(test_prompt, slots)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            ttft_ms = (time.perf_counter() - start) * 1000.0
            decode_samples: list[float] = []
            next_token = output.last_logits.argmax(dim=-1, keepdim=True)
            for _ in range(8):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                start = time.perf_counter()
                output = executor.decode(
                    next_token,
                    slots,
                    trusted_token_ids=True,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                decode_samples.append((time.perf_counter() - start) * 1000.0)
                next_token = output.last_logits.argmax(dim=-1, keepdim=True)
            executor.release_slots(slots)
            if repeat_index >= args.warmup:
                ttft_samples.append(ttft_ms)
                tpot_samples.extend(decode_samples)
        return {
            "ttft_p50_ms": statistics.median(ttft_samples),
            "tpot_p50_ms": statistics.median(tpot_samples),
            "ttft_samples": len(ttft_samples),
            "tpot_samples": len(tpot_samples),
        }

    latency = {
        "fixed": measure(fixed_runtime),
        "paged": measure(paged_runtime),
    }
    latency["paged_vs_fixed"] = {
        "ttft_ratio": (
            latency["paged"]["ttft_p50_ms"] / latency["fixed"]["ttft_p50_ms"]
        ),
        "tpot_ratio": (
            latency["paged"]["tpot_p50_ms"] / latency["fixed"]["tpot_p50_ms"]
        ),
    }

    def populate_metrics(executor: ReferenceExecutor) -> dict[str, object]:
        slots = executor.lease_slots(8)
        layer_keys = [
            torch.randn(
                8,
                model_config.num_key_value_heads,
                32,
                model_config.head_dim,
                device=device,
                dtype=dtype,
            )
            for _ in range(model_config.num_hidden_layers)
        ]
        executor.cache.append_all_layers(
            slots,
            expected_start=0,
            layer_keys=layer_keys,
            layer_values=layer_keys,
        )
        active_metrics = asdict(executor.cache.metrics())
        oom_rollback_passed: bool | None = None
        if runtime_is_paged := (executor.runtime.cache_backend == "paged"):
            overflow = [
                torch.randn(
                    8,
                    model_config.num_key_value_heads,
                    49,
                    model_config.head_dim,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(model_config.num_hidden_layers)
            ]
            before_lengths = executor.cache.snapshot(slots).lengths
            before_blocks = executor.cache.metrics().allocated_blocks
            try:
                executor.cache.append_all_layers(
                    slots,
                    expected_start=32,
                    layer_keys=overflow,
                    layer_values=overflow,
                )
                oom_rollback_passed = False
            except RuntimeError as error:
                oom_rollback_passed = (
                    "out of blocks" in str(error)
                    and executor.cache.snapshot(slots).lengths == before_lengths
                    and executor.cache.metrics().allocated_blocks == before_blocks
                )
        executor.release_slots(slots)
        reused_slots = executor.lease_slots(8)
        reuse_passed = reused_slots == slots
        executor.release_slots(reused_slots)
        return {
            "active": active_metrics,
            "release_and_request_id_reuse_passed": reuse_passed,
            "oom_rollback_passed": oom_rollback_passed if runtime_is_paged else None,
        }

    capacity = {
        "workload": {
            "active_requests": 8,
            "tokens_per_request": 32,
            "used_tokens": 256,
        },
        "fixed": populate_metrics(ReferenceExecutor(model, fixed_runtime)),
        "paged": populate_metrics(ReferenceExecutor(model, paged_runtime)),
    }
    fixed_bytes = capacity["fixed"]["active"]["physical_bytes"]
    paged_bytes = capacity["paged"]["active"]["physical_bytes"]
    capacity["physical_memory_reduction_fraction"] = 1.0 - paged_bytes / fixed_bytes

    result = {
        "environment": {
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "device": str(device),
            "device_name": (
                torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
            ),
            "dtype": args.dtype,
        },
        "model": asdict(model_config),
        "runtime": {
            "fixed": asdict(fixed_runtime),
            "paged": asdict(paged_runtime),
        },
        "correctness": {
            "fixed_vs_paged_max_abs_diff_per_step": max_abs_diffs,
            "max_abs_diff": max(max_abs_diffs),
            "passed": max(max_abs_diffs) <= (2e-3 if args.dtype != "float32" else 1e-5),
        },
        "capacity": capacity,
        "latency_baseline": latency,
        "interpretation": {
            "paged_is_cuda_kernel_fused": False,
            "latency_is_a_regression_gate_not_the_current_optimization_target": True,
            "next_dependency": "request scheduler and admission control",
        },
    }
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
