#!/usr/bin/env python3
"""Microbenchmark fused RoPE + KV append against its PyTorch reference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import sys
import time


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def parse_case(value: str) -> tuple[int, int, int, int]:
    try:
        dimensions = tuple(int(part) for part in value.lower().split("x"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("case must use BxHxTxD integers") from error
    if len(dimensions) != 4 or any(dimension <= 0 for dimension in dimensions):
        raise argparse.ArgumentTypeError("case must use four positive BxHxTxD values")
    return dimensions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case",
        action="append",
        type=parse_case,
        dest="cases",
        help="repeatable BxHxTxD; defaults cover Decode and Prefill",
    )
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--inner-iterations", type=int, default=50)
    parser.add_argument("--warmup-iterations", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260806)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.samples <= 0 or args.inner_iterations <= 0 or args.warmup_iterations < 0:
        raise ValueError("sample/iteration counts must be positive; warmup may be zero")

    import torch

    from nanoinfer.benchmark import summarize
    from nanoinfer.ops import (
        cuda_extension_available,
        rope_kv_append,
        rope_kv_append_reference,
    )
    from nanoinfer.rope import build_rope_cache

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if not cuda_extension_available():
        raise RuntimeError("NanoInfer CUDA extension is not available")
    cases = args.cases or [
        (1, 8, 1, 64),
        (1, 8, 128, 64),
        (4, 8, 1, 64),
        (4, 8, 128, 64),
    ]
    device = torch.device("cuda:0")
    torch.manual_seed(args.seed)

    def time_operation(operation) -> dict[str, object]:
        for _ in range(args.warmup_iterations):
            operation()
        torch.cuda.synchronize(device)
        host_samples: list[float] = []
        device_samples: list[float] = []
        for _ in range(args.samples):
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            started = time.perf_counter_ns()
            start_event.record()
            for _ in range(args.inner_iterations):
                operation()
            end_event.record()
            end_event.synchronize()
            host_ms = (time.perf_counter_ns() - started) / 1_000_000.0
            host_samples.append(host_ms / args.inner_iterations)
            device_samples.append(
                start_event.elapsed_time(end_event) / args.inner_iterations
            )
        return {
            "raw_host_ms": host_samples,
            "raw_device_ms": device_samples,
            "host_ms": summarize(tuple(host_samples)).__dict__,
            "device_ms": summarize(tuple(device_samples)).__dict__,
        }

    results = []
    for batch, heads, tokens, head_dim in cases:
        hidden_size = heads * head_dim
        packed = torch.randn(
            batch,
            tokens,
            3 * hidden_size,
            device=device,
            dtype=torch.float16,
        )
        q_raw, k_raw, v_raw = packed.chunk(3, dim=-1)

        def split(values: torch.Tensor) -> torch.Tensor:
            return values.reshape(batch, tokens, heads, head_dim).transpose(1, 2)

        queries, keys, values = split(q_raw), split(k_raw), split(v_raw)
        capacity = max(512, tokens + 8)
        start = 4
        cos_cache, sin_cache = build_rope_cache(capacity, head_dim, 10_000.0)
        cos_cache = cos_cache.to(device=device, dtype=torch.float16)
        sin_cache = sin_cache.to(device=device, dtype=torch.float16)
        positions = torch.arange(
            start,
            start + tokens,
            device=device,
            dtype=torch.long,
        ).expand(batch, -1)
        slots = tuple(range(batch))
        slot_indices = torch.arange(batch, device=device, dtype=torch.long)
        reference_keys = torch.empty(
            batch,
            heads,
            capacity,
            head_dim,
            device=device,
            dtype=torch.float16,
        )
        reference_values = torch.empty_like(reference_keys)
        fused_keys = torch.empty_like(reference_keys)
        fused_values = torch.empty_like(reference_keys)

        reference_output = rope_kv_append_reference(
            queries,
            keys,
            values,
            cos_cache,
            sin_cache,
            positions,
            reference_keys,
            reference_values,
            slots,
            start=start,
        )
        fused_output = rope_kv_append(
            queries,
            keys,
            values,
            cos_cache,
            sin_cache,
            positions,
            fused_keys,
            fused_values,
            slots,
            start=start,
            slot_indices=slot_indices,
        )
        torch.cuda.synchronize(device)
        output_error = float(
            (fused_output.float() - reference_output.float()).abs().max().item()
        )
        key_error = float(
            (
                fused_keys[:, :, start : start + tokens].float()
                - reference_keys[:, :, start : start + tokens].float()
            )
            .abs()
            .max()
            .item()
        )
        value_error = float(
            (
                fused_values[:, :, start : start + tokens].float()
                - reference_values[:, :, start : start + tokens].float()
            )
            .abs()
            .max()
            .item()
        )
        if max(output_error, key_error, value_error) > 2.0e-3:
            raise RuntimeError("fused operator exceeds the FP16 reference tolerance")

        reference_timing = time_operation(
            lambda: rope_kv_append_reference(
                queries,
                keys,
                values,
                cos_cache,
                sin_cache,
                positions,
                reference_keys,
                reference_values,
                slots,
                start=start,
            )
        )
        fused_timing = time_operation(
            lambda: rope_kv_append(
                queries,
                keys,
                values,
                cos_cache,
                sin_cache,
                positions,
                fused_keys,
                fused_values,
                slots,
                start=start,
                slot_indices=slot_indices,
            )
        )
        reference_p50 = reference_timing["host_ms"]["p50"]
        fused_p50 = fused_timing["host_ms"]["p50"]
        results.append(
            {
                "shape": {"B": batch, "H": heads, "T": tokens, "D": head_dim},
                "input_strides": {
                    "q": list(queries.stride()),
                    "k": list(keys.stride()),
                    "v": list(values.stride()),
                },
                "max_abs_error": {
                    "queries": output_error,
                    "keys": key_error,
                    "values": value_error,
                },
                "reference": reference_timing,
                "fused": fused_timing,
                "host_speedup_p50": reference_p50 / fused_p50,
            }
        )

    output = {
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "device_name": torch.cuda.get_device_name(device),
            "nanoinfer_cuda_extension": cuda_extension_available(),
        },
        "measurement": {
            "samples": args.samples,
            "inner_iterations": args.inner_iterations,
            "warmup_iterations": args.warmup_iterations,
            "timing": "batched CUDA events and synchronized host wall time per call",
        },
        "results": results,
    }
    serialized = json.dumps(output, ensure_ascii=False, indent=2)
    output_path = args.output.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
