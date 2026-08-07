#!/usr/bin/env python3
"""Run a serial B/P/O sweep through the standard performance harness."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_SCRIPT = PROJECT_ROOT / "scripts" / "run_performance_baseline.py"
SRC_ROOT = PROJECT_ROOT / "src"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--warmup-runs", type=int, default=2)
    parser.add_argument("--measured-runs", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cases = (
        (1, 32, 32),
        (1, 128, 32),
        (1, 256, 32),
        (4, 32, 32),
        (4, 128, 32),
        (4, 256, 32),
    )
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(SRC_ROOT)
    summary = []
    for batch, prompt, output_tokens in cases:
        name = f"b{batch}_p{prompt}_o{output_tokens}_fp16_sdpa.json"
        result_path = output_dir / name
        command = [
            sys.executable,
            str(BENCHMARK_SCRIPT),
            "--device",
            "cuda:0",
            "--dtype",
            "float16",
            "--attention-backend",
            "sdpa",
            "--batch-size",
            str(batch),
            "--prompt-length",
            str(prompt),
            "--output-tokens",
            str(output_tokens),
            "--warmup-runs",
            str(args.warmup_runs),
            "--measured-runs",
            str(args.measured_runs),
            "--output",
            str(result_path),
        ]
        subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            env=environment,
            stdout=subprocess.DEVNULL,
            check=True,
        )
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if not result["environment"]["nanoinfer_cuda_extension"]:
            raise RuntimeError("shape sweep did not load the CUDA extension")
        row = {
            "batch_size": batch,
            "prompt_length": prompt,
            "output_tokens": output_tokens,
            "cached": result["results"]["cached"]["summary"],
            "full_prefix": result["results"]["full_prefix"]["summary"],
            "artifact": name,
        }
        cached_tpot = row["cached"]["tpot_ms"]["p50"]
        full_tpot = row["full_prefix"]["tpot_ms"]["p50"]
        row["cached_tpot_speedup_vs_full"] = full_tpot / cached_tpot
        summary.append(row)

    summary_path = output_dir / "shape_sweep_summary.json"
    serialized = json.dumps(
        {
            "measurement": {
                "warmup_runs": args.warmup_runs,
                "measured_runs": args.measured_runs,
                "serial_execution": True,
                "common": "8-layer C512 FP16 SDPA, output_tokens=32",
            },
            "results": summary,
        },
        ensure_ascii=False,
        indent=2,
    )
    summary_path.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
