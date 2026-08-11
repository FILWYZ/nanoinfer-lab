#!/usr/bin/env python3
"""Validate benchmark contracts and generate a consolidated comparison report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nanoinfer", type=Path, required=True)
    parser.add_argument("--transformers", type=Path, required=True)
    parser.add_argument("--nanoinfer-openai", type=Path, required=True)
    parser.add_argument("--vllm-openai", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args()


def load(path: Path) -> dict[str, object]:
    return json.loads(path.expanduser().resolve().read_text(encoding="utf-8"))


def assert_same_contract(payloads: tuple[dict[str, object], ...]) -> None:
    keys = (
        "request_rates",
        "requests_per_rate",
        "warmup_requests_per_rate",
        "max_new_tokens",
        "sampling",
        "prompt_texts",
        "prompt_token_ids",
    )
    reference = payloads[0]["contract"]
    for payload in payloads:
        if not payload["passed"]:
            raise ValueError(f"backend did not pass: {payload['backend']}")
        for key in keys:
            if payload["contract"][key] != reference[key]:
                raise ValueError(f"benchmark contract mismatch: {key}")


def by_rate(payload: dict[str, object]) -> dict[float, dict[str, object]]:
    return {float(result["request_rate"]): result for result in payload["results"]}


def compare(
    candidate: dict[str, object],
    baseline: dict[str, object],
) -> list[dict[str, float]]:
    candidate_rates = by_rate(candidate)
    baseline_rates = by_rate(baseline)
    results = []
    for rate in sorted(candidate_rates):
        current = candidate_rates[rate]
        reference = baseline_rates[rate]
        results.append(
            {
                "request_rate": rate,
                "request_throughput_ratio": current["request_throughput"]
                / reference["request_throughput"],
                "token_throughput_ratio": current["token_throughput"]
                / reference["token_throughput"],
                "ttft_p95_ratio": current["ttft_s"]["p95"]
                / reference["ttft_s"]["p95"],
                "tpot_p95_ratio": current["tpot_s"]["p95"]
                / reference["tpot_s"]["p95"],
                "e2e_p95_ratio": current["e2e_s"]["p95"]
                / reference["e2e_s"]["p95"],
            }
        )
    return results


def render_table(payload: dict[str, object]) -> list[str]:
    lines = [
        f"### {payload['backend']}",
        "",
        "| Req/s | Req throughput | Tok throughput | TTFT P95 ms | TPOT P95 ms | E2E P95 ms | Fail |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in payload["results"]:
        lines.append(
            "| {rate:g} | {req:.2f} | {tok:.2f} | {ttft:.2f} | {tpot:.2f} | {e2e:.2f} | {failed} |".format(
                rate=result["request_rate"],
                req=result["request_throughput"],
                tok=result["token_throughput"],
                ttft=result["ttft_s"]["p95"] * 1_000.0,
                tpot=result["tpot_s"]["p95"] * 1_000.0,
                e2e=result["e2e_s"]["p95"] * 1_000.0,
                failed=result["failed_requests"],
            )
        )
    return lines


def render_comparison(
    title: str,
    comparison: list[dict[str, float]],
) -> list[str]:
    lines = [
        f"### {title}",
        "",
        "比值小于 1 的 latency 更好；比值大于 1 的 throughput 更好。",
        "",
        "| Req/s | Req throughput ratio | Tok throughput ratio | TTFT P95 ratio | TPOT P95 ratio | E2E P95 ratio |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for result in comparison:
        lines.append(
            "| {request_rate:g} | {request_throughput_ratio:.2f}x | {token_throughput_ratio:.2f}x | {ttft_p95_ratio:.2f}x | {tpot_p95_ratio:.2f}x | {e2e_p95_ratio:.2f}x |".format(
                **result
            )
        )
    return lines


def main() -> None:
    args = parse_args()
    nano = load(args.nanoinfer)
    transformers = load(args.transformers)
    nano_http = load(args.nanoinfer_openai)
    vllm_http = load(args.vllm_openai)
    payloads = (nano, transformers, nano_http, vllm_http)
    assert_same_contract(payloads)
    runtime_comparison = compare(nano, transformers)
    http_comparison = compare(nano_http, vllm_http)
    output = {
        "passed": True,
        "contract": nano["contract"],
        "environments": {
            payload["backend"]: payload["environment"] for payload in payloads
        },
        "results": {
            payload["backend"]: payload["results"] for payload in payloads
        },
        "comparisons": {
            "nanoinfer_vs_transformers_in_process": runtime_comparison,
            "nanoinfer_vs_vllm_openai": http_comparison,
        },
        "interpretation": {
            "in_process": "NanoInfer vs Transformers excludes HTTP transport.",
            "openai": "NanoInfer vs vLLM uses the same HTTP/SSE client contract.",
            "queue_latency": "External OpenAI API comparison cannot observe per-request internal queue latency.",
        },
    }
    output_path = args.output.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# NanoInfer M10 Online Benchmark Report",
        "",
        "所有后端已通过同一 prompt token、输出长度、greedy 和 deterministic open-loop 合同检查。",
        "",
        "## 原始结果",
        "",
    ]
    for source in payloads:
        lines.extend((*render_table(source), ""))
    lines.extend(
        (
            "## 公平对比",
            "",
            *render_comparison(
                "NanoInfer / Transformers（in-process）",
                runtime_comparison,
            ),
            "",
            *render_comparison(
                "NanoInfer / vLLM（OpenAI HTTP/SSE）",
                http_comparison,
            ),
            "",
        )
    )
    args.report.expanduser().resolve().write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
