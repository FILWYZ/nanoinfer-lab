#!/usr/bin/env python3
"""Run reproducible open-loop benchmarks for NanoInfer or HF Transformers."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
from dataclasses import asdict
from pathlib import Path

import httpx
import torch

from nanoinfer.huggingface import load_hf_tokenizer
from nanoinfer.observability import NanoInferMetrics
from nanoinfer.online_benchmark import (
    BackendGeneration,
    OnlineBenchmarkResult,
    run_open_loop,
    summarize,
)
from nanoinfer.server import DTYPES, build_hf_server

DEFAULT_PROMPTS = (
    "用一句话解释 KV Cache。",
    "什么是 Continuous Batching？",
    "简述 CUDA Graph 的作用。",
    "为什么推理服务需要请求调度器？",
)


class NanoInferBackend:
    name = "nanoinfer"

    def __init__(self, components) -> None:
        self.components = components

    async def start(self) -> None:
        await self.components.manager.start()

    async def close(self) -> None:
        await self.components.manager.shutdown()

    def reset_diagnostics(self) -> None:
        self.components.manager.metrics = NanoInferMetrics()

    def diagnostics(self) -> dict[str, object]:
        observations = self.components.manager.metrics.snapshot()
        diagnostics = {
            "manager": asdict(self.components.manager.snapshot()),
            "batch_size": asdict(summarize(observations.batch_sizes)),
            "prefill_latency_s": asdict(
                summarize(observations.prefill_latency_s)
            ),
            "decode_latency_s": asdict(
                summarize(observations.decode_latency_s)
            ),
            "iterations": observations.iterations,
            "prefill_groups": observations.prefill_groups,
            "decode_groups": observations.decode_groups,
            "input_tokens": observations.input_tokens,
            "output_tokens": observations.output_tokens,
        }
        prefix_cache = self.components.runner.engine.prefix_cache
        if prefix_cache is not None:
            diagnostics["prefix_cache"] = asdict(prefix_cache.metrics())
        return diagnostics

    async def generate(
        self,
        request_id: str,
        prompt_token_ids: tuple[int, ...],
        max_new_tokens: int,
    ) -> BackendGeneration:
        engine_id = f"{request_id}-{uuid.uuid4().hex[:12]}"
        handle = await self.components.manager.submit(
            prompt_token_ids,
            max_new_tokens=max_new_tokens,
            eos_token_ids=(),
            request_id=engine_id,
        )
        token_timestamps: list[float] = []
        async for event in handle.events():
            if event.token_id is not None:
                token_timestamps.append(time.perf_counter())
            if event.error_detail is not None:
                raise RuntimeError(event.error_detail)
        await handle.result()
        finished_at_s = time.perf_counter()
        snapshot = await asyncio.to_thread(
            self.components.runner.snapshots,
            (engine_id,),
        )
        if len(token_timestamps) != max_new_tokens:
            raise RuntimeError(
                f"expected {max_new_tokens} tokens, got {len(token_timestamps)}"
            )
        return BackendGeneration(
            token_timestamps_s=tuple(token_timestamps),
            finished_at_s=finished_at_s,
            queue_latency_s=snapshot[0].queue_latency_s,
        )


class TransformersBackend:
    name = "transformers-eager-serial"

    def __init__(self, model, device: torch.device) -> None:
        self.model = model
        self.device = device
        self._lock = asyncio.Lock()

    async def start(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def generate(
        self,
        request_id: str,
        prompt_token_ids: tuple[int, ...],
        max_new_tokens: int,
    ) -> BackendGeneration:
        del request_id
        queued_at_s = time.perf_counter()
        async with self._lock:
            acquired_at_s = time.perf_counter()
            timestamps, finished_at_s = await asyncio.to_thread(
                self._generate_sync,
                prompt_token_ids,
                max_new_tokens,
            )
        return BackendGeneration(
            token_timestamps_s=timestamps,
            finished_at_s=finished_at_s,
            queue_latency_s=acquired_at_s - queued_at_s,
        )

    def _generate_sync(
        self,
        prompt_token_ids: tuple[int, ...],
        max_new_tokens: int,
    ) -> tuple[tuple[float, ...], float]:
        input_ids = torch.tensor(
            (prompt_token_ids,),
            dtype=torch.long,
            device=self.device,
        )
        past_key_values = None
        timestamps: list[float] = []
        with torch.inference_mode():
            for _ in range(max_new_tokens):
                outputs = self.model(
                    input_ids=input_ids,
                    past_key_values=past_key_values,
                    use_cache=True,
                )
                input_ids = outputs.logits[:, -1, :].argmax(
                    dim=-1,
                    keepdim=True,
                )
                past_key_values = outputs.past_key_values
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                timestamps.append(time.perf_counter())
        return tuple(timestamps), time.perf_counter()


class OpenAIBackend:
    def __init__(
        self,
        *,
        base_url: str,
        model_id: str,
        tokenizer,
        name: str,
    ) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.model_id = model_id
        self.tokenizer = tokenizer
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(120.0),
            limits=httpx.Limits(max_connections=256, max_keepalive_connections=64),
        )

    async def start(self) -> None:
        response = await self.client.get(f"{self.base_url}/health")
        response.raise_for_status()

    async def close(self) -> None:
        await self.client.aclose()

    async def generate(
        self,
        request_id: str,
        prompt_token_ids: tuple[int, ...],
        max_new_tokens: int,
    ) -> BackendGeneration:
        del request_id
        prompt = self.tokenizer.decode(
            prompt_token_ids,
            skip_special_tokens=False,
        )
        timestamps: list[float] = []
        async with self.client.stream(
            "POST",
            f"{self.base_url}/v1/completions",
            json={
                "model": self.model_id,
                "prompt": prompt,
                "max_tokens": max_new_tokens,
                "temperature": 0.0,
                "stream": True,
                "ignore_eos": True,
            },
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                payload = json.loads(data)
                choice = payload["choices"][0]
                if choice.get("text", ""):
                    timestamps.append(time.perf_counter())
        if len(timestamps) != max_new_tokens:
            raise RuntimeError(
                f"expected {max_new_tokens} SSE tokens, got {len(timestamps)}"
            )
        return BackendGeneration(
            token_timestamps_s=tuple(timestamps),
            finished_at_s=time.perf_counter(),
            queue_latency_s=None,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--backend",
        choices=("nanoinfer", "transformers", "openai"),
        required=True,
    )
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=tuple(DTYPES), default="bfloat16")
    parser.add_argument("--request-rates", default="1,5,10,20")
    parser.add_argument("--requests-per-rate", type=int, default=20)
    parser.add_argument("--warmup-requests", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--max-batch-size", type=int, default=16)
    parser.add_argument("--max-sequence-length", type=int, default=128)
    parser.add_argument("--prefill-chunk-size", type=int)
    parser.add_argument("--prefix-cache-capacity-tokens", type=int, default=0)
    parser.add_argument("--prompt-repeat", type=int, default=1)
    parser.add_argument("--prompt-variants", type=int, default=1)
    parser.add_argument("--cache-capacity-tokens", type=int, default=4096)
    parser.add_argument("--graph-mode", default="auto")
    parser.add_argument(
        "--decode-grouping",
        choices=("exact", "ragged", "adaptive"),
        default="ragged",
    )
    parser.add_argument(
        "--prefill-logits",
        choices=("full", "last"),
        default="last",
    )
    parser.add_argument(
        "--decode-output",
        choices=("logits", "argmax"),
        default="logits",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model-id")
    parser.add_argument("--backend-name", default="openai-serving")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    return parser.parse_args()


def parse_rates(value: str) -> tuple[float, ...]:
    rates = tuple(float(item.strip()) for item in value.split(","))
    if not rates or any(rate <= 0.0 for rate in rates):
        raise ValueError("request rates must be positive")
    return rates


def build_backend(args: argparse.Namespace):
    model_path = args.model_path.expanduser().resolve()
    if args.backend == "openai":
        if args.model_id is None:
            raise ValueError("--model-id is required for the OpenAI backend")
        tokenizer = load_hf_tokenizer(model_path)
        return (
            OpenAIBackend(
                base_url=args.base_url,
                model_id=args.model_id,
                tokenizer=tokenizer,
                name=args.backend_name,
            ),
            tokenizer,
        )
    if args.backend == "nanoinfer":
        components = build_hf_server(
            model_path,
            model_id="qwen2.5-0.5b-nanoinfer",
            device=args.device,
            dtype=args.dtype,
            max_batch_size=args.max_batch_size,
            max_sequence_length=args.max_sequence_length,
            cache_capacity_tokens=args.cache_capacity_tokens,
            kv_block_size=16,
            max_num_tokens=args.cache_capacity_tokens,
            graph_mode=args.graph_mode,
            decode_grouping=(
                "context_bucket"
                if args.decode_grouping == "ragged"
                else args.decode_grouping
            ),
            prefill_last_token_only=args.prefill_logits == "last",
            prefill_chunk_size=args.prefill_chunk_size,
            prefix_cache_capacity_tokens=args.prefix_cache_capacity_tokens,
            greedy_argmax_in_graph=args.decode_output == "argmax",
            max_queue_size=max(128, args.requests_per_rate * 2),
            request_timeout_s=120.0,
        )
        return NanoInferBackend(components), components.tokenizer

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device(args.device)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=DTYPES[args.dtype],
        local_files_only=True,
        attn_implementation="sdpa",
    ).to(device)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
        use_fast=True,
    )
    return TransformersBackend(model, device), tokenizer


def encode_prompts(
    tokenizer,
    *,
    repeat: int = 1,
    variants: int = 1,
) -> tuple[tuple[int, ...], ...]:
    if type(repeat) is not int or repeat <= 0:
        raise ValueError("prompt repeat must be a positive int")
    if type(variants) is not int or variants <= 0:
        raise ValueError("prompt variants must be a positive int")
    texts = (
        DEFAULT_PROMPTS
        if variants == 1
        else tuple(
            f"{DEFAULT_PROMPTS[index % len(DEFAULT_PROMPTS)]} 唯一编号 {index}。"
            for index in range(variants)
        )
    )
    return tuple(
        tuple(
            int(token_id)
            for token_id in tokenizer.encode(
                prompt * repeat,
                add_special_tokens=False,
            )
        )
        for prompt in texts
    )


async def execute(args: argparse.Namespace) -> dict[str, object]:
    backend, tokenizer = build_backend(args)
    prompts = encode_prompts(
        tokenizer,
        repeat=args.prompt_repeat,
        variants=args.prompt_variants,
    )
    rates = parse_rates(args.request_rates)
    await backend.start()
    results: list[OnlineBenchmarkResult] = []
    diagnostics: dict[str, object] = {}
    try:
        for rate in rates:
            if args.warmup_requests > 0:
                await run_open_loop(
                    backend,
                    prompts,
                    request_rate=rate,
                    num_requests=args.warmup_requests,
                    max_new_tokens=args.max_new_tokens,
                )
            if isinstance(backend, NanoInferBackend):
                backend.reset_diagnostics()
            result = await run_open_loop(
                backend,
                prompts,
                request_rate=rate,
                num_requests=args.requests_per_rate,
                max_new_tokens=args.max_new_tokens,
            )
            results.append(result)
            if isinstance(backend, NanoInferBackend):
                diagnostics[f"{rate:g}"] = backend.diagnostics()
    finally:
        await backend.close()

    passed = all(
        result.failed_requests == 0
        and result.completed_requests == args.requests_per_rate
        and result.output_tokens
        == args.requests_per_rate * args.max_new_tokens
        for result in results
    )
    return {
        "passed": passed,
        "environment": {
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "device": args.device,
            "device_name": (
                torch.cuda.get_device_name(torch.device(args.device))
                if torch.device(args.device).type == "cuda"
                else "cpu"
            ),
            "dtype": args.dtype,
            "model_path": str(args.model_path.expanduser().resolve()),
        },
        "contract": {
            "arrival_pattern": "deterministic_open_loop",
            "request_rates": rates,
            "requests_per_rate": args.requests_per_rate,
            "warmup_requests_per_rate": args.warmup_requests,
            "max_new_tokens": args.max_new_tokens,
            "sampling": "greedy; fixed output length; EOS disabled",
            "decode_grouping": args.decode_grouping,
            "prefill_logits": args.prefill_logits,
            "decode_output": args.decode_output,
            "prompt_texts": DEFAULT_PROMPTS,
            "prompt_repeat": args.prompt_repeat,
            "prompt_variants": args.prompt_variants,
            "prompt_token_ids": prompts,
            "prefill_chunk_size": args.prefill_chunk_size,
            "prefix_cache_capacity_tokens": args.prefix_cache_capacity_tokens,
        },
        "backend": backend.name,
        "results": [result.to_dict() for result in results],
        "backend_diagnostics": diagnostics,
    }


def milliseconds(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 1_000.0:.2f}"


def render_markdown(payload: dict[str, object]) -> str:
    lines = [
        f"# Online Benchmark: {payload['backend']}",
        "",
        "| Req/s | Complete | Fail | TTFT P50/P95/P99 ms | TPOT P50/P95/P99 ms | E2E P95 ms | Queue P95 ms | Req Throughput | Tok Throughput |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in payload["results"]:
        ttft = result["ttft_s"]
        tpot = result["tpot_s"]
        lines.append(
            "| {rate:g} | {completed} | {failed} | {ttft} | {tpot} | {e2e} | {queue} | {request_tp:.2f} | {token_tp:.2f} |".format(
                rate=result["request_rate"],
                completed=result["completed_requests"],
                failed=result["failed_requests"],
                ttft="/".join(
                    milliseconds(ttft[key]) for key in ("p50", "p95", "p99")
                ),
                tpot="/".join(
                    milliseconds(tpot[key]) for key in ("p50", "p95", "p99")
                ),
                e2e=milliseconds(result["e2e_s"]["p95"]),
                queue=milliseconds(result["queue_latency_s"]["p95"]),
                request_tp=result["request_throughput"],
                token_tp=result["token_throughput"],
            )
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    payload = asyncio.run(execute(args))
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    report = (
        args.report.expanduser().resolve()
        if args.report is not None
        else output.with_suffix(".md")
    )
    report.write_text(render_markdown(payload), encoding="utf-8")
    print(render_markdown(payload))
    if not payload["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
