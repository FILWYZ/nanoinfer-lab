#!/usr/bin/env python3
"""Benchmark full-sequence versus last-token-only Prefill projection."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from nanoinfer.server import build_hf_server


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--prompt-lengths", default="64,128")
    parser.add_argument("--warmup-runs", type=int, default=5)
    parser.add_argument("--measured-runs", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def percentile(samples: list[float], fraction: float) -> float:
    ordered = sorted(samples)
    return ordered[round((len(ordered) - 1) * fraction)]


def main() -> None:
    args = parse_args()
    lengths = tuple(int(value) for value in args.prompt_lengths.split(","))
    if not lengths or any(length <= 0 for length in lengths):
        raise ValueError("prompt lengths must be positive")
    components = build_hf_server(
        args.model_path,
        device=args.device,
        dtype=args.dtype,
        max_batch_size=1,
        max_sequence_length=max(lengths),
        cache_capacity_tokens=max(lengths),
        graph_mode="off",
    )
    executor = components.runner.engine.executor
    device = torch.device(args.device)
    torch.manual_seed(20260808)
    results: list[dict[str, object]] = []

    for prompt_length in lengths:
        prompt = torch.randint(
            0,
            executor.model.config.vocab_size,
            (1, prompt_length),
            device=device,
        )

        def run_once(last_token_only: bool) -> tuple[torch.Tensor, float, int]:
            slots = executor.lease_slots(1)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                memory_before = torch.cuda.memory_allocated(device)
                torch.cuda.reset_peak_memory_stats(device)
            else:
                memory_before = 0
            started_at = time.perf_counter()
            output = executor.prefill(
                prompt,
                slots,
                last_token_only=last_token_only,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                transient_bytes = max(
                    0,
                    torch.cuda.max_memory_allocated(device) - memory_before,
                )
            else:
                transient_bytes = 0
            elapsed_ms = (time.perf_counter() - started_at) * 1_000.0
            logits = output.last_logits.clone()
            executor.release_slots(slots)
            return logits, elapsed_ms, transient_bytes

        for _ in range(args.warmup_runs):
            run_once(False)
            run_once(True)
        samples = {"full": [], "last": []}
        transient_memory = {"full": [], "last": []}
        maximum_difference = 0.0
        for _ in range(args.measured_runs):
            full_logits, full_ms, full_bytes = run_once(False)
            last_logits, last_ms, last_bytes = run_once(True)
            samples["full"].append(full_ms)
            samples["last"].append(last_ms)
            transient_memory["full"].append(full_bytes)
            transient_memory["last"].append(last_bytes)
            maximum_difference = max(
                maximum_difference,
                float((full_logits - last_logits).abs().max().item()),
            )
        full_p50 = statistics.median(samples["full"])
        last_p50 = statistics.median(samples["last"])
        results.append(
            {
                "prompt_length": prompt_length,
                "full_ms": {
                    "samples": samples["full"],
                    "p50": full_p50,
                    "p95": percentile(samples["full"], 0.95),
                },
                "last_ms": {
                    "samples": samples["last"],
                    "p50": last_p50,
                    "p95": percentile(samples["last"], 0.95),
                },
                "speedup": full_p50 / last_p50,
                "peak_transient_bytes": {
                    "full": max(transient_memory["full"]),
                    "last": max(transient_memory["last"]),
                    "saved": max(transient_memory["full"])
                    - max(transient_memory["last"]),
                },
                "last_logits_max_abs_diff": maximum_difference,
            }
        )

    payload = {
        "passed": all(result["last_logits_max_abs_diff"] == 0.0 for result in results),
        "environment": {
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "dtype": args.dtype,
            "model_path": str(args.model_path.resolve()),
        },
        "contract": {
            "batch_size": 1,
            "prompt_lengths": lengths,
            "warmup_runs": args.warmup_runs,
            "measured_runs": args.measured_runs,
            "alternating_order": "full_then_last_per_repeat",
        },
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if not payload["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
