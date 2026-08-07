#!/usr/bin/env python3
"""Microbenchmark fused residual Add+RMSNorm against its PyTorch reference."""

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


def parse_shape(value: str) -> tuple[int, int, int]:
    try:
        shape = tuple(int(part) for part in value.lower().split("x"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("shape must use BxTxC integers") from error
    if len(shape) != 3 or any(dimension <= 0 for dimension in shape):
        raise argparse.ArgumentTypeError("shape must use three positive BxTxC values")
    return shape


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shape", action="append", type=parse_shape, dest="shapes")
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--inner-iterations", type=int, default=100)
    parser.add_argument("--warmup-iterations", type=int, default=20)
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
        add_rmsnorm,
        add_rmsnorm_reference,
        cuda_extension_available,
    )

    if not torch.cuda.is_available() or not cuda_extension_available():
        raise RuntimeError("CUDA and the NanoInfer extension are required")
    shapes = args.shapes or (
        (1, 1, 512),
        (4, 1, 512),
        (1, 128, 512),
        (4, 128, 512),
    )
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
            host_samples.append(
                ((time.perf_counter_ns() - started) / 1_000_000.0)
                / args.inner_iterations
            )
            device_samples.append(
                start_event.elapsed_time(end_event) / args.inner_iterations
            )
        return {
            "host_ms": summarize(tuple(host_samples)).__dict__,
            "device_ms": summarize(tuple(device_samples)).__dict__,
            "raw_host_ms": host_samples,
            "raw_device_ms": device_samples,
        }

    results = []
    for shape in shapes:
        inputs = torch.randn(*shape, device=device, dtype=torch.float16)
        residual = torch.randn_like(inputs)
        weight = torch.randn(shape[-1], device=device, dtype=torch.float16)
        expected = add_rmsnorm_reference(inputs, residual, weight, 1.0e-6)
        actual = add_rmsnorm(inputs, residual, weight, 1.0e-6)
        torch.cuda.synchronize(device)
        sum_error = float((actual[0].float() - expected[0].float()).abs().max())
        norm_error = float((actual[1].float() - expected[1].float()).abs().max())
        if sum_error != 0.0 or norm_error > 2.0e-3:
            raise RuntimeError("fused Add+RMSNorm exceeds the FP16 reference tolerance")
        reference = time_operation(
            lambda: add_rmsnorm_reference(inputs, residual, weight, 1.0e-6)
        )
        fused = time_operation(
            lambda: add_rmsnorm(inputs, residual, weight, 1.0e-6)
        )
        results.append(
            {
                "shape": list(shape),
                "sum_max_abs_error": sum_error,
                "norm_max_abs_error": norm_error,
                "reference": reference,
                "fused": fused,
                "host_speedup_p50": reference["host_ms"]["p50"]
                / fused["host_ms"]["p50"],
                "device_speedup_p50": reference["device_ms"]["p50"]
                / fused["device_ms"]["p50"],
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
