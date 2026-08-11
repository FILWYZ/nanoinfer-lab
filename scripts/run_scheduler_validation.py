#!/usr/bin/env python3
"""Generate M4 Scheduler admission, lifecycle, and overhead evidence."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--dtype",
        choices=("float32", "float16", "bfloat16"),
        default="float16",
    )
    parser.add_argument("--overhead-rounds", type=int, default=200)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


class LogicalClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def main() -> None:
    args = parse_args()

    import torch

    from nanoinfer.baseline import torch_dtype_from_name
    from nanoinfer.config import ModelConfig, RuntimeConfig
    from nanoinfer.executor import ReferenceExecutor
    from nanoinfer.model import NanoInferModel
    from nanoinfer.scheduler import FCFSScheduler, SchedulerConfig

    if args.overhead_rounds <= 0:
        raise ValueError("overhead_rounds must be positive")
    device = torch.device(args.device)
    dtype = torch_dtype_from_name(args.dtype)
    torch.manual_seed(20260808)
    model_config = ModelConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=192,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
    )

    def build_executor(*, capacity: int, max_batch_size: int = 4) -> ReferenceExecutor:
        runtime = RuntimeConfig(
            device=args.device,
            dtype=args.dtype,
            max_batch_size=max_batch_size,
            max_sequence_length=16,
            cache_capacity_tokens=capacity,
            attention_backend="sdpa",
            cache_backend="paged",
            kv_block_size=4,
        )
        runtime.validate_structure()
        model = NanoInferModel(model_config).eval().to(device=device, dtype=dtype)
        return ReferenceExecutor(model, runtime)

    clock = LogicalClock()
    token_executor = build_executor(capacity=32)
    token_scheduler = FCFSScheduler(
        token_executor,
        SchedulerConfig(max_batch_size=3, max_num_tokens=10),
        clock=clock,
    )
    token_workload = (
        ("r1", tuple(range(1, 7)), 2),
        ("r2", tuple(range(11, 16)), 3),
        ("r3", tuple(range(21, 25)), 4),
    )
    for request_id, prompt, max_new_tokens in token_workload:
        token_scheduler.submit(
            request_id,
            prompt,
            max_new_tokens=max_new_tokens,
        )
        clock.advance(0.001)
    clock.advance(0.047)
    token_rounds: list[dict[str, object]] = []
    first = token_scheduler.schedule()
    token_rounds.append(asdict(first))
    for request_id in first.admitted_request_ids:
        token_scheduler.execute_prefill(request_id)
        token_scheduler.finish(request_id)
    clock.advance(0.050)
    second = token_scheduler.schedule()
    token_rounds.append(asdict(second))
    for request_id in second.admitted_request_ids:
        token_scheduler.execute_prefill(request_id)
        token_scheduler.finish(request_id)
    token_snapshot = asdict(token_scheduler.snapshot())

    kv_clock = LogicalClock()
    kv_executor = build_executor(capacity=16)
    kv_scheduler = FCFSScheduler(
        kv_executor,
        SchedulerConfig(max_batch_size=4, max_num_tokens=16),
        clock=kv_clock,
    )
    kv_scheduler.submit("large", (1, 2, 3, 4), max_new_tokens=8)
    kv_scheduler.submit("blocked", (5, 6, 7, 8), max_new_tokens=4)
    kv_first = kv_scheduler.schedule()
    kv_scheduler.execute_prefill("large")
    kv_scheduler.finish("large")
    kv_second = kv_scheduler.schedule()
    kv_scheduler.execute_prefill("blocked")
    kv_scheduler.finish("blocked")
    kv_scenario = {
        "first_decision": asdict(kv_first),
        "second_decision": asdict(kv_second),
        "final_snapshot": asdict(kv_scheduler.snapshot()),
        "final_cache_metrics": asdict(kv_executor.cache.metrics()),
    }

    failure_executor = build_executor(capacity=16, max_batch_size=2)
    failure_scheduler = FCFSScheduler(
        failure_executor,
        SchedulerConfig(max_batch_size=2, max_num_tokens=8),
    )
    failure_scheduler.submit("failure", (1, 2, 3, 4), max_new_tokens=4)
    failure_scheduler.schedule()
    failure_scheduler.execute_prefill("failure")
    failure_observed = False
    try:
        failure_scheduler.execute_decode("failure", model_config.vocab_size)
    except ValueError:
        failure_observed = True
    failure_scenario = {
        "failure_observed": failure_observed,
        "request_status": failure_scheduler.get_request("failure").status.value,
        "scheduler_snapshot": asdict(failure_scheduler.snapshot()),
        "cache_metrics": asdict(failure_executor.cache.metrics()),
    }

    overhead_executor = build_executor(capacity=32, max_batch_size=8)
    overhead_scheduler = FCFSScheduler(
        overhead_executor,
        SchedulerConfig(max_batch_size=8, max_num_tokens=64),
    )
    decision_samples_us: list[float] = []
    request_counter = 0
    for _ in range(args.overhead_rounds):
        wave: list[str] = []
        for _ in range(8):
            request_id = f"overhead-{request_counter}"
            request_counter += 1
            wave.append(request_id)
            overhead_scheduler.submit(
                request_id,
                (1, 2, 3, 4),
                max_new_tokens=0,
            )
        start = time.perf_counter_ns()
        decision = overhead_scheduler.schedule()
        elapsed_us = (time.perf_counter_ns() - start) / 1_000.0
        decision_samples_us.append(elapsed_us)
        if decision.admitted_request_ids != tuple(wave):
            raise RuntimeError("overhead workload admission mismatch")
        for request_id in wave:
            overhead_scheduler.finish(request_id)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    result = {
        "environment": {
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "device": str(device),
            "device_name": (
                torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
            ),
            "dtype": args.dtype,
        },
        "model": asdict(model_config),
        "token_budget_fcfs": {
            "workload": [
                {
                    "request_id": request_id,
                    "prompt_tokens": len(prompt),
                    "max_new_tokens": max_new_tokens,
                }
                for request_id, prompt, max_new_tokens in token_workload
            ],
            "rounds": token_rounds,
            "final_snapshot": token_snapshot,
            "final_cache_metrics": asdict(token_executor.cache.metrics()),
        },
        "kv_admission": kv_scenario,
        "failure_cleanup": failure_scenario,
        "decision_overhead": {
            "rounds": args.overhead_rounds,
            "requests_per_round": 8,
            "p50_us": statistics.median(decision_samples_us),
            "p95_us": sorted(decision_samples_us)[
                max(0, math.ceil(0.95 * len(decision_samples_us)) - 1)
            ],
            "max_us": max(decision_samples_us),
        },
        "interpretation": {
            "reservation_policy": "worst_case_prompt_plus_max_new_tokens",
            "fcfs_head_of_line_bypass": False,
            "chunked_prefill_supported": False,
            "next_dependency": "continuous batching execution loop",
        },
    }
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
