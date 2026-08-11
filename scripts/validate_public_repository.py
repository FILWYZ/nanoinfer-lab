"""Validate the standalone public repository without importing PyTorch."""

from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
MARKDOWN_LINK = re.compile(r"!?\[[^\]]*]\(([^)]+)\)")
PRIVATE_MARKERS = (
    "/Users/filwyz",
    "/home/asus",
    "AIInfraGuide",
    "18870807528",
    "@163.com",
)
REQUIRED_PATHS = (
    ".github/workflows/ci.yml",
    ".gitignore",
    "LICENSE",
    "README.md",
    "Dockerfile",
    "docker-compose.yml",
    "docs/OPTIMIZATION_ROUTE.zh-CN.md",
    "docs/FINAL_OPTIMIZATION_RELEASE_REPORT.zh-CN.md",
    "artifacts/final_release/final_repeated_qwen25_rtx5060_v2.json",
    "src/nanoinfer/paged_cache.py",
    "src/nanoinfer/scheduler.py",
    "src/nanoinfer/continuous_batching.py",
    "src/nanoinfer/cuda_graph.py",
    "src/nanoinfer/serving.py",
    "tests/test_paged_cache.py",
    "tests/test_scheduler.py",
    "tests/test_continuous_batching.py",
)
FORBIDDEN_PUBLIC_PATHS = (
    "STATUS.md",
    "docs/LEARNING_PLAN.md",
    "docs/FINAL_UNIFIED_TEACHING_GUIDE.zh-CN.md",
    "docs/NANOINFER_BIG_TECH_INTERVIEW_PLAYBOOK.zh-CN.md",
)


def validate_paths() -> None:
    missing = [path for path in REQUIRED_PATHS if not (ROOT / path).exists()]
    if missing:
        raise RuntimeError(f"missing required paths: {', '.join(missing)}")
    leaked = [path for path in FORBIDDEN_PUBLIC_PATHS if (ROOT / path).exists()]
    if leaked:
        raise RuntimeError(f"internal learning files are public: {', '.join(leaked)}")


def validate_markdown_links() -> None:
    broken: list[str] = []
    for markdown_file in sorted(ROOT.rglob("*.md")):
        if ".git" in markdown_file.parts:
            continue
        text = markdown_file.read_text(encoding="utf-8")
        for raw_target in MARKDOWN_LINK.findall(text):
            target = raw_target.strip().split()[0].strip("<>")
            if not target or target.startswith(("#", "http://", "https://", "mailto:")):
                continue
            path_text = unquote(target.split("#", 1)[0])
            resolved = (markdown_file.parent / path_text).resolve()
            if not resolved.exists():
                broken.append(f"{markdown_file.relative_to(ROOT)}: {target}")
    if broken:
        raise RuntimeError("broken Markdown links:\n  " + "\n  ".join(broken))


def validate_public_text() -> None:
    checked_suffixes = {
        ".cpp",
        ".cu",
        ".h",
        ".json",
        ".md",
        ".py",
        ".toml",
        ".txt",
        ".yml",
        ".yaml",
    }
    findings: list[str] = []
    for path in ROOT.rglob("*"):
        if (
            not path.is_file()
            or path.resolve() == Path(__file__).resolve()
            or ".git" in path.parts
            or path.suffix not in checked_suffixes
        ):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for marker in PRIVATE_MARKERS:
            if marker in text:
                findings.append(f"{path.relative_to(ROOT)}: {marker}")
    if findings:
        raise RuntimeError("private markers found:\n  " + "\n  ".join(findings))


def validate_no_model_weights() -> None:
    forbidden_suffixes = {".safetensors", ".bin", ".pt", ".pth"}
    weights = [
        str(path.relative_to(ROOT))
        for path in ROOT.rglob("*")
        if path.is_file() and path.suffix in forbidden_suffixes and ".git" not in path.parts
    ]
    if weights:
        raise RuntimeError(f"model/checkpoint files must not be committed: {weights}")


def validate_final_metrics() -> None:
    artifact = json.loads(
        (
            ROOT
            / "artifacts/final_release/final_repeated_qwen25_rtx5060_v2.json"
        ).read_text(encoding="utf-8")
    )
    if artifact.get("passed") is not True:
        raise RuntimeError("final release artifact is not marked passed")
    result = next(row for row in artifact["results"] if row["request_rate"] == 20.0)
    expected = {
        "request_throughput": 18.086824862273726,
        "token_throughput": 289.3891977963796,
    }
    for field, value in expected.items():
        if abs(float(result[field]) - value) > 1e-9:
            raise RuntimeError(f"unexpected final metric {field}: {result[field]}")


def main() -> None:
    validate_paths()
    validate_markdown_links()
    validate_public_text()
    validate_no_model_weights()
    validate_final_metrics()
    print("public repository validation passed")


if __name__ == "__main__":
    main()
