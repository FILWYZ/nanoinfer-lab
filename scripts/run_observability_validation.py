#!/usr/bin/env python3
"""Generate a real-model Prometheus/Grafana observability evidence artifact."""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
from dataclasses import asdict
from pathlib import Path

import torch

from nanoinfer.server import build_hf_server


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def percentile(values: tuple[float, ...], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, round((len(ordered) - 1) * fraction)))
    return ordered[index]


def summarize(values: tuple[float, ...]) -> dict[str, float | int | None]:
    return {
        "count": len(values),
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
        "mean": statistics.fmean(values) if values else None,
    }


async def run_requests(components) -> tuple[object, str]:
    manager = components.manager
    tokenizer = components.tokenizer
    await manager.start()
    prompt = tuple(tokenizer.encode("用一句话解释KV Cache。"))
    eos_token_ids = (
        (tokenizer.eos_token_id,)
        if tokenizer.eos_token_id is not None
        else ()
    )
    handles = await asyncio.gather(
        *(
            manager.submit(
                prompt,
                max_new_tokens=4,
                eos_token_ids=eos_token_ids,
            )
            for _ in range(4)
        )
    )
    await asyncio.gather(*(handle.result() for handle in handles))
    snapshot = manager.snapshot()
    rendered = manager.render_metrics()
    await manager.shutdown()
    return snapshot, rendered


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    components = build_hf_server(
        args.model_path,
        model_id="qwen2.5-0.5b-nanoinfer",
        device="cuda:0",
        dtype="bfloat16",
        max_batch_size=2,
        max_sequence_length=128,
        cache_capacity_tokens=256,
        kv_block_size=16,
        max_num_tokens=128,
        graph_mode="auto",
    )
    manager_snapshot, rendered = asyncio.run(run_requests(components))
    observations = components.manager.metrics.snapshot()
    dashboard_path = (
        PROJECT_ROOT / "deploy/grafana/dashboards/nanoinfer-overview.json"
    )
    dashboard = json.loads(dashboard_path.read_text(encoding="utf-8"))
    panel_titles = tuple(panel["title"] for panel in dashboard["panels"])
    expressions = tuple(
        target["expr"]
        for panel in dashboard["panels"]
        for target in panel.get("targets", ())
    )
    required_metrics = (
        "nanoinfer_ttft_seconds_bucket",
        "nanoinfer_tpot_seconds_bucket",
        "nanoinfer_e2e_latency_seconds_bucket",
        "nanoinfer_queue_latency_seconds_bucket",
        "nanoinfer_prefill_latency_seconds_bucket",
        "nanoinfer_decode_latency_seconds_bucket",
        "nanoinfer_tokens_emitted_total",
        "nanoinfer_batch_size_observed_bucket",
        "nanoinfer_kv_utilization",
        "nanoinfer_gpu_memory_allocated_bytes",
    )
    required_metrics_present = {
        name: name in rendered for name in required_metrics
    }
    result = {
        "environment": {
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "device_name": torch.cuda.get_device_name(0),
            "dtype": "bfloat16",
            "model": "Qwen2.5-0.5B",
        },
        "workload": {
            "requests": 4,
            "max_batch_size": 2,
            "max_new_tokens": 4,
        },
        "manager": asdict(manager_snapshot),
        "latencies_seconds": {
            "ttft": summarize(observations.ttft_s),
            "tpot": summarize(observations.tpot_s),
            "e2e": summarize(observations.e2e_s),
            "queue": summarize(observations.queue_latency_s),
            "prefill": summarize(observations.prefill_latency_s),
            "decode": summarize(observations.decode_latency_s),
        },
        "batch_size": summarize(observations.batch_sizes),
        "tokens": {
            "input": observations.input_tokens,
            "output": observations.output_tokens,
        },
        "prometheus": {
            "required_metrics_present": required_metrics_present,
            "text_bytes": len(rendered.encode("utf-8")),
        },
        "grafana": {
            "dashboard_uid": dashboard["uid"],
            "panel_count": len(dashboard["panels"]),
            "panel_titles": panel_titles,
            "histogram_quantile_queries": sum(
                "histogram_quantile" in expression for expression in expressions
            ),
        },
    }
    result["passed"] = (
        manager_snapshot.completed_requests == 4
        and manager_snapshot.failed_requests == 0
        and manager_snapshot.active_requests == 0
        and manager_snapshot.kv_used_tokens == 0
        and observations.output_tokens == 16
        and len(observations.ttft_s) == 4
        and len(observations.e2e_s) == 4
        and all(required_metrics_present.values())
        and len(dashboard["panels"]) >= 9
    )
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
