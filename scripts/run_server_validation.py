#!/usr/bin/env python3
"""Run and persist the complete Day 05/06 server validation matrix."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shlex
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--minimind-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    minimind_root = args.minimind_root.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    environment["MINIMINDLAB_ROOT"] = str(minimind_root)

    commands = [
        [
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            "tests",
            "-v",
        ]
    ]
    for script_name in ("run_reference_baseline.py", "run_cached_baseline.py"):
        for device, dtype, backend in (
            ("cpu", "float32", "eager"),
            ("cuda:0", "float32", "eager"),
            ("cuda:0", "float16", "eager"),
            ("cuda:0", "float16", "sdpa"),
        ):
            commands.append(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "scripts" / script_name),
                    "--minimind-root",
                    str(minimind_root),
                    "--device",
                    device,
                    "--dtype",
                    dtype,
                    "--attention-backend",
                    backend,
                ]
            )
    for device, dtype, backend in (
        ("cpu", "float32", "eager"),
        ("cuda:0", "float16", "eager"),
        ("cuda:0", "float16", "sdpa"),
    ):
        commands.append(
            [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "run_generation_baseline.py"),
                "--minimind-root",
                str(minimind_root),
                "--device",
                device,
                "--dtype",
                dtype,
                "--attention-backend",
                backend,
            ]
        )

    sections = [
        "NanoInfer server validation",
        f"timestamp_utc={datetime.now(timezone.utc).isoformat()}",
        f"python={sys.executable}",
        f"project={PROJECT_ROOT}",
        f"minimind={minimind_root}",
    ]
    failed = False
    for command in commands:
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        sections.extend(
            [
                "",
                f"COMMAND: {shlex.join(command)}",
                f"RETURN_CODE: {completed.returncode}",
                "STDOUT:",
                completed.stdout.rstrip(),
                "STDERR:",
                completed.stderr.rstrip(),
            ]
        )
        failed = failed or completed.returncode != 0

    rendered = "\n".join(sections) + "\n"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(rendered, encoding="utf-8")
    print(rendered)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
