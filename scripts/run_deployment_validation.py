#!/usr/bin/env python3
"""Record NanoInfer deployment prerequisites and static contract validation."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def command_version(command: str, *args: str) -> str | None:
    executable = shutil.which(command)
    if executable is None:
        return None
    result = subprocess.run(
        (executable, *args),
        capture_output=True,
        check=False,
        text=True,
        timeout=20,
    )
    output = (result.stdout or result.stderr).strip().splitlines()
    return output[0] if result.returncode == 0 and output else None


def main() -> None:
    args = parse_args()
    compose_path = PROJECT_ROOT / "docker-compose.yml"
    compose = yaml.safe_load(compose_path.read_text(encoding="utf-8"))

    test = subprocess.run(
        [sys.executable, "-m", "unittest", "tests/test_deployment.py"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        check=False,
        text=True,
    )
    docker_version = command_version("docker", "--version")
    compose_version = (
        command_version("docker", "compose", "version") if docker_version else None
    )
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    payload = {
        "schema_version": 1,
        "stage": "M11 deployment engineering",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "host": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "gpu": device_name,
        },
        "deployment": {
            "services": sorted(compose["services"]),
            "docker_version": docker_version,
            "compose_version": compose_version,
            "live_compose_validated": False,
            "live_compose_blocker": (
                None
                if docker_version and compose_version
                else "Docker Engine / Compose is unavailable on this WSL host"
            ),
        },
        "static_contracts": {
            "passed": test.returncode == 0,
            "returncode": test.returncode,
            "stdout": test.stdout.strip(),
            "stderr": test.stderr.strip(),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if test.returncode:
        raise SystemExit(test.returncode)


if __name__ == "__main__":
    main()
