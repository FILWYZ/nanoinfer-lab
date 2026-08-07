#!/usr/bin/env python3
"""Microbenchmark fused SwiGLU against its PyTorch reference."""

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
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
    from nanoinfer.ops import cuda_extension_available, swiglu, swiglu_reference

    if not torch.cuda.is_available() or not cuda_extension_available():
        raise RuntimeError("CUDA and the NanoInfer extension are required")
    device = torch.device("cuda:0")
    torch.manual_seed(args.seed)
    shapes = ((1, 1, 1408), (4, 1, 1408), (1, 128, 1408), (4, 128, 1408))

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
    for batch, tokens, width in shapes:
        packed = torch.randn(
            batch,
            tokens,
            2 * width,
            device=device,
            dtype=torch.float16,
        )
        gate, up = packed.chunk(2, dim=-1)
        expected = swiglu_reference(gate, up)
        actual = swiglu(gate, up)
        torch.cuda.synchronize(device)
        difference = (actual.float() - expected.float()).abs()
        max_error = float(difference.max().item())
        mean_error = float(difference.mean().item())
        if max_error > 2.0e-3:
            raise RuntimeError("fused SwiGLU exceeds the FP16 reference tolerance")
        reference = time_operation(lambda: swiglu_reference(gate, up))
        fused = time_operation(lambda: swiglu(gate, up))
        results.append(
            {
                "shape": [batch, tokens, width],
                "input_strides": {"gate": list(gate.stride()), "up": list(up.stride())},
                "max_abs_error": max_error,
                "mean_abs_error": mean_error,
                "reference": reference,
                "fused": fused,
                "host_speedup_p50": reference["host_ms"]["p50"]
                / fused["host_ms"]["p50"],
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
