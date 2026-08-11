#!/usr/bin/env python3
"""Validate NanoInfer's OpenAI-compatible ASGI surface with real HF weights."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from nanoinfer.server import build_hf_server


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--model-id", default="qwen2.5-0.5b-nanoinfer")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--graph-mode", default="auto")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def parse_metrics(text: str) -> dict[str, float]:
    result: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name, value = line.split()
        result[name] = float(value)
    return result


def main() -> None:
    args = parse_args()
    started_at = time.perf_counter()
    components = build_hf_server(
        args.model_path,
        model_id=args.model_id,
        device=args.device,
        dtype=args.dtype,
        max_batch_size=2,
        max_sequence_length=128,
        cache_capacity_tokens=256,
        kv_block_size=16,
        max_num_tokens=128,
        graph_mode=args.graph_mode,
    )
    startup_s = time.perf_counter() - started_at
    endpoint_results: dict[str, object] = {}
    with TestClient(components.app) as client:
        health = client.get("/health")
        models = client.get("/v1/models")

        started_at = time.perf_counter()
        completion = client.post(
            "/v1/completions",
            json={
                "model": args.model_id,
                "prompt": "用一句话解释KV Cache。",
                "max_tokens": 4,
            },
        )
        completion_s = time.perf_counter() - started_at

        started_at = time.perf_counter()
        chat = client.post(
            "/v1/chat/completions",
            json={
                "model": args.model_id,
                "messages": [{"role": "user", "content": "你好"}],
                "max_tokens": 4,
            },
        )
        chat_s = time.perf_counter() - started_at

        started_at = time.perf_counter()
        with client.stream(
            "POST",
            "/v1/completions",
            json={
                "model": args.model_id,
                "prompt": "AI Infra是",
                "max_tokens": 3,
                "stream": True,
            },
        ) as stream_response:
            stream_text = "".join(stream_response.iter_text())
            stream_status = stream_response.status_code
        stream_s = time.perf_counter() - started_at
        metrics_response = client.get("/metrics")
        metrics = parse_metrics(metrics_response.text)

        completion_body = completion.json()
        chat_body = chat.json()
        endpoint_results = {
            "health": {"status": health.status_code, "body": health.json()},
            "models": {"status": models.status_code, "body": models.json()},
            "completion": {
                "status": completion.status_code,
                "latency_s": completion_s,
                "finish_reason": completion_body["choices"][0]["finish_reason"],
                "usage": completion_body["usage"],
                "text": completion_body["choices"][0]["text"],
            },
            "chat_completion": {
                "status": chat.status_code,
                "latency_s": chat_s,
                "finish_reason": chat_body["choices"][0]["finish_reason"],
                "usage": chat_body["usage"],
                "role": chat_body["choices"][0]["message"]["role"],
                "text": chat_body["choices"][0]["message"]["content"],
            },
            "sse": {
                "status": stream_status,
                "latency_s": stream_s,
                "chunks": stream_text.count("data: {"),
                "done": stream_text.rstrip().endswith("data: [DONE]"),
            },
            "metrics": {"status": metrics_response.status_code, "values": metrics},
        }

    statuses = (
        endpoint_results["health"]["status"],
        endpoint_results["models"]["status"],
        endpoint_results["completion"]["status"],
        endpoint_results["chat_completion"]["status"],
        endpoint_results["sse"]["status"],
        endpoint_results["metrics"]["status"],
    )
    passed = (
        all(status == 200 for status in statuses)
        and endpoint_results["sse"]["done"]
        and metrics["nanoinfer_requests_completed_total"] == 3
        and metrics["nanoinfer_requests_failed_total"] == 0
        and metrics["nanoinfer_requests_active"] == 0
    )
    result = {
        "passed": passed,
        "transport": "FastAPI TestClient ASGI; real uvicorn loopback validated separately",
        "model_path": str(args.model_path.resolve()),
        "model_id": args.model_id,
        "device": args.device,
        "dtype": args.dtype,
        "graph_mode": args.graph_mode,
        "startup_s": startup_s,
        "endpoints": endpoint_results,
    }
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
