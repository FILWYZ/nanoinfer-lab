#!/usr/bin/env python3
"""Benchmark grouped Continuous Batching against sequential cached execution."""

from __future__ import annotations

import argparse
import json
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
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, round((len(ordered) - 1) * fraction)))
    return ordered[index]


def main() -> None:
    args = parse_args()

    import torch

    from nanoinfer.baseline import torch_dtype_from_name
    from nanoinfer.config import ModelConfig, RuntimeConfig
    from nanoinfer.continuous_batching import ContinuousBatchEngine
    from nanoinfer.executor import ReferenceExecutor
    from nanoinfer.model import NanoInferModel
    from nanoinfer.scheduler import FCFSScheduler, SchedulerConfig

    if args.warmup < 0 or args.repeats <= 0:
        raise ValueError("warmup must be non-negative and repeats positive")
    device = torch.device(args.device)
    dtype = torch_dtype_from_name(args.dtype)
    torch.manual_seed(20260808)
    model_config = ModelConfig(
        vocab_size=2048,
        hidden_size=256,
        intermediate_size=768,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    runtime = RuntimeConfig(
        device=args.device,
        dtype=args.dtype,
        max_batch_size=8,
        max_sequence_length=64,
        cache_capacity_tokens=512,
        attention_backend="sdpa",
        cache_backend="paged",
        kv_block_size=8,
    )
    runtime.validate_structure()
    model = NanoInferModel(model_config).eval().to(device=device, dtype=dtype)
    generator = torch.Generator(device=device).manual_seed(20260808)

    def make_workload(
        prompt_lengths: tuple[int, ...],
        output_lengths: tuple[int, ...],
    ) -> tuple[tuple[torch.Tensor, int], ...]:
        return tuple(
            (
                torch.randint(
                    0,
                    model_config.vocab_size,
                    (prompt_length,),
                    generator=generator,
                    device=device,
                ),
                output_length,
            )
            for prompt_length, output_length in zip(prompt_lengths, output_lengths)
        )

    workloads = {
        "uniform": make_workload((16,) * 8, (8,) * 8),
        "mixed": make_workload(
            (8, 12, 16, 8, 12, 16, 20, 24),
            (4, 5, 6, 7, 8, 4, 5, 6),
        ),
    }

    def synchronize() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def run_sequential(
        executor: ReferenceExecutor,
        workload: tuple[tuple[torch.Tensor, int], ...],
    ) -> tuple[tuple[int, ...], ...]:
        outputs: list[tuple[int, ...]] = []
        for prompt, output_length in workload:
            slots = executor.lease_slots(1)
            generated: list[int] = []
            try:
                result = executor.prefill(prompt.unsqueeze(0), slots)
                token = int(result.last_logits.argmax(dim=-1).item())
                generated.append(token)
                for _ in range(output_length - 1):
                    result = executor.decode(
                        torch.tensor([[token]], device=device, dtype=torch.long),
                        slots,
                        trusted_token_ids=True,
                    )
                    token = int(result.last_logits.argmax(dim=-1).item())
                    generated.append(token)
            finally:
                executor.release_slots(slots)
            outputs.append(tuple(generated))
        return tuple(outputs)

    def run_continuous(
        executor: ReferenceExecutor,
        workload: tuple[tuple[torch.Tensor, int], ...],
        run_id: int,
    ) -> tuple[tuple[tuple[int, ...], ...], dict[str, object]]:
        scheduler = FCFSScheduler(
            executor,
            SchedulerConfig(max_batch_size=8, max_num_tokens=128),
        )
        engine = ContinuousBatchEngine(scheduler)
        request_ids: list[str] = []
        for index, (prompt, output_length) in enumerate(workload):
            request_id = f"run-{run_id}-request-{index}"
            request_ids.append(request_id)
            engine.submit(
                request_id,
                tuple(int(value) for value in prompt.tolist()),
                max_new_tokens=output_length,
            )
        iterations = engine.run_until_idle(max_iterations=16)
        outputs = tuple(
            tuple(engine.request_state(request_id).generated_token_ids)
            for request_id in request_ids
        )
        metadata = {
            "engine_snapshot": asdict(engine.snapshot()),
            "iteration_batch_sizes": [
                iteration.processed_requests for iteration in iterations
            ],
            "prefill_group_sizes": [
                group.batch_size
                for iteration in iterations
                for group in iteration.prefill_groups
            ],
            "decode_group_sizes": [
                group.batch_size
                for iteration in iterations
                for group in iteration.decode_groups
            ],
            "final_cache_metrics": asdict(executor.cache.metrics()),
        }
        return outputs, metadata

    benchmark_results: dict[str, object] = {}
    run_id = 0
    for workload_name, workload in workloads.items():
        sequential_executor = ReferenceExecutor(model, runtime)
        continuous_executor = ReferenceExecutor(model, runtime)
        sequential_ms: list[float] = []
        continuous_ms: list[float] = []
        last_metadata: dict[str, object] = {}
        correctness_passed = True
        total_runs = args.warmup + args.repeats
        for repeat_index in range(total_runs):
            synchronize()
            start = time.perf_counter()
            sequential_outputs = run_sequential(sequential_executor, workload)
            synchronize()
            sequential_elapsed = (time.perf_counter() - start) * 1000.0

            synchronize()
            start = time.perf_counter()
            continuous_outputs, last_metadata = run_continuous(
                continuous_executor,
                workload,
                run_id,
            )
            run_id += 1
            synchronize()
            continuous_elapsed = (time.perf_counter() - start) * 1000.0
            correctness_passed &= continuous_outputs == sequential_outputs
            if repeat_index >= args.warmup:
                sequential_ms.append(sequential_elapsed)
                continuous_ms.append(continuous_elapsed)

        requests = len(workload)
        output_tokens = sum(output_length for _, output_length in workload)
        sequential_p50 = statistics.median(sequential_ms)
        continuous_p50 = statistics.median(continuous_ms)
        benchmark_results[workload_name] = {
            "workload": {
                "requests": requests,
                "prompt_lengths": [int(prompt.numel()) for prompt, _ in workload],
                "output_lengths": [length for _, length in workload],
                "output_tokens": output_tokens,
            },
            "correctness": {
                "continuous_outputs_equal_sequential": correctness_passed,
            },
            "sequential": {
                "e2e_p50_ms": sequential_p50,
                "e2e_p95_ms": percentile(sequential_ms, 0.95),
                "request_throughput_p50": requests / (sequential_p50 / 1000.0),
                "token_throughput_p50": output_tokens / (sequential_p50 / 1000.0),
            },
            "continuous": {
                "e2e_p50_ms": continuous_p50,
                "e2e_p95_ms": percentile(continuous_ms, 0.95),
                "request_throughput_p50": requests / (continuous_p50 / 1000.0),
                "token_throughput_p50": output_tokens / (continuous_p50 / 1000.0),
            },
            "speedup": {
                "e2e": sequential_p50 / continuous_p50,
                "request_throughput": sequential_p50 / continuous_p50,
                "token_throughput": sequential_p50 / continuous_p50,
            },
            "last_run": last_metadata,
        }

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
        "runtime": asdict(runtime),
        "methodology": {
            "warmup": args.warmup,
            "repeats": args.repeats,
            "sequential_and_continuous_share_model_weights": True,
            "token_selection": "greedy_argmax",
            "network_and_tokenizer_included": False,
        },
        "benchmarks": benchmark_results,
        "interpretation": {
            "batching_mode": "grouped_by_phase_and_cache_length",
            "ragged_paged_attention": False,
            "new_requests_can_join_each_iteration": True,
            "finished_requests_release_kv_immediately": True,
            "next_dependency": "CUDA Graph bucketed decode",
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
