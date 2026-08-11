#!/usr/bin/env python3
"""Validate and benchmark static eager vs CUDA Graph Paged Decode."""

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
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--steps", type=int, default=32)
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
    from nanoinfer.cuda_graph import CUDAGraphDecodeDispatcher
    from nanoinfer.executor import ReferenceExecutor
    from nanoinfer.model import NanoInferModel
    from nanoinfer.scheduler import FCFSScheduler, SchedulerConfig

    if args.warmup < 1 or args.steps <= 0:
        raise ValueError("warmup must be positive and steps must be positive")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("this validation requires CUDA")
    dtype = torch_dtype_from_name(args.dtype)
    torch.manual_seed(20260808)
    model_config = ModelConfig(
        vocab_size=2048,
        hidden_size=256,
        intermediate_size=768,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    runtime = RuntimeConfig(
        device=args.device,
        dtype=args.dtype,
        max_batch_size=16,
        max_sequence_length=256,
        cache_capacity_tokens=4096,
        attention_backend="sdpa",
        cache_backend="paged",
        kv_block_size=16,
    )
    runtime.validate_structure()
    model = NanoInferModel(model_config).eval().to(device=device, dtype=dtype)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("norm.weight"):
                parameter.fill_(1.0)
            else:
                parameter.normal_(mean=0.0, std=0.02)
    generator = torch.Generator(device=device).manual_seed(20260808)
    batch_buckets = (1, 2, 4, 8, 16)
    context_buckets = (16, 32, 64, 128, 256)

    def synchronize() -> None:
        torch.cuda.synchronize(device)

    def build() -> ReferenceExecutor:
        return ReferenceExecutor(model, runtime)

    def run_path(batch_size: int, mode: str) -> dict[str, object]:
        executor = build()
        slots = executor.lease_slots(batch_size)
        prompt = torch.randint(
            0,
            model_config.vocab_size,
            (batch_size, 128),
            generator=generator,
            device=device,
        )
        output = executor.prefill(prompt, slots)
        token = output.last_logits.argmax(dim=-1, keepdim=True)
        dispatcher = (
            None
            if mode == "reference_eager"
            else CUDAGraphDecodeDispatcher(
                executor,
                batch_buckets=batch_buckets,
                context_buckets=context_buckets,
                mode="eager_static" if mode == "static_eager" else "cuda_graph",
            )
        )

        for _ in range(args.warmup):
            if dispatcher is None:
                output = executor.decode(token, slots, trusted_token_ids=True)
            else:
                output = dispatcher.decode(token, slots, trusted_token_ids=True)
            token = output.last_logits.argmax(dim=-1, keepdim=True)
        synchronize()

        submission_us: list[float] = []
        starts: list[torch.cuda.Event] = []
        ends: list[torch.cuda.Event] = []
        wall_started = time.perf_counter()
        for _ in range(args.steps):
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            submitted_at = time.perf_counter()
            if dispatcher is None:
                output = executor.decode(token, slots, trusted_token_ids=True)
            else:
                output = dispatcher.decode(token, slots, trusted_token_ids=True)
            submission_us.append((time.perf_counter() - submitted_at) * 1_000_000.0)
            end_event.record()
            starts.append(start_event)
            ends.append(end_event)
            token = output.last_logits.argmax(dim=-1, keepdim=True)
        synchronize()
        elapsed_s = time.perf_counter() - wall_started
        gpu_ms = [start.elapsed_time(end) for start, end in zip(starts, ends)]
        metrics = asdict(dispatcher.metrics()) if dispatcher is not None else None
        executor.release_slots(slots)
        return {
            "mode": mode,
            "batch_size": batch_size,
            "steps": args.steps,
            "submission_p50_us": statistics.median(submission_us),
            "submission_p95_us": percentile(submission_us, 0.95),
            "gpu_p50_ms": statistics.median(gpu_ms),
            "gpu_p95_ms": percentile(gpu_ms, 0.95),
            "tpot_ms": elapsed_s * 1000.0 / args.steps,
            "token_throughput": batch_size * args.steps / elapsed_s,
            "dispatcher": metrics,
        }

    def correctness(batch_size: int) -> dict[str, object]:
        reference = build()
        static = build()
        graphed = build()
        reference_slots = reference.lease_slots(batch_size)
        static_slots = static.lease_slots(batch_size)
        graph_slots = graphed.lease_slots(batch_size)
        prompt = torch.randint(
            0,
            model_config.vocab_size,
            (batch_size, 127),
            generator=generator,
            device=device,
        )
        reference_output = reference.prefill(prompt, reference_slots)
        static.prefill(prompt, static_slots)
        graphed.prefill(prompt, graph_slots)
        static_dispatcher = CUDAGraphDecodeDispatcher(
            static,
            batch_buckets=batch_buckets,
            context_buckets=context_buckets,
            mode="eager_static",
        )
        dispatcher = CUDAGraphDecodeDispatcher(
            graphed,
            batch_buckets=batch_buckets,
            context_buckets=context_buckets,
            mode="cuda_graph",
        )
        token = reference_output.last_logits.argmax(dim=-1, keepdim=True)
        reference_graph_max_abs_diff = 0.0
        static_graph_max_abs_diff = 0.0
        reference_graph_close = True
        static_graph_close = True
        greedy_equal = True
        cache_lengths_equal = True
        for _ in range(4):
            expected = reference.decode(token, reference_slots, trusted_token_ids=True)
            static_output = static_dispatcher.decode(
                token, static_slots, trusted_token_ids=True
            )
            actual = dispatcher.decode(token, graph_slots, trusted_token_ids=True)
            reference_graph_max_abs_diff = max(
                reference_graph_max_abs_diff,
                float((expected.logits - actual.logits).abs().max().item()),
            )
            static_graph_max_abs_diff = max(
                static_graph_max_abs_diff,
                float((static_output.logits - actual.logits).abs().max().item()),
            )
            reference_graph_close &= bool(
                torch.allclose(expected.logits, actual.logits, atol=5e-3, rtol=5e-3)
            )
            static_graph_close &= bool(
                torch.allclose(
                    static_output.logits,
                    actual.logits,
                    atol=5e-3,
                    rtol=5e-3,
                )
            )
            greedy_equal &= bool(
                torch.equal(
                    expected.last_logits.argmax(dim=-1),
                    actual.last_logits.argmax(dim=-1),
                )
                and torch.equal(
                    static_output.last_logits.argmax(dim=-1),
                    actual.last_logits.argmax(dim=-1),
                )
            )
            cache_lengths_equal &= (
                expected.cache.lengths
                == static_output.cache.lengths
                == actual.cache.lengths
            )
            token = expected.last_logits.argmax(dim=-1, keepdim=True)
        reference.release_slots(reference_slots)
        static.release_slots(static_slots)
        graphed.release_slots(graph_slots)
        return {
            "reference_vs_graph_max_abs_diff": reference_graph_max_abs_diff,
            "static_vs_graph_max_abs_diff": static_graph_max_abs_diff,
            "atol": 5e-3,
            "rtol": 5e-3,
            "reference_vs_graph_close": reference_graph_close,
            "static_vs_graph_close": static_graph_close,
            "greedy_tokens_equal": greedy_equal,
            "cache_lengths_equal": cache_lengths_equal,
            "final_graph_metrics": asdict(dispatcher.metrics()),
        }

    results: dict[str, object] = {}
    for batch_size in batch_buckets:
        reference = run_path(batch_size, "reference_eager")
        static = run_path(batch_size, "static_eager")
        graphed = run_path(batch_size, "cuda_graph")
        results[f"b{batch_size}"] = {
            "reference_eager": reference,
            "static_eager": static,
            "cuda_graph": graphed,
            "graph_vs_static": {
                "submission_speedup": (
                    static["submission_p50_us"] / graphed["submission_p50_us"]
                ),
                "tpot_speedup": static["tpot_ms"] / graphed["tpot_ms"],
            },
            "graph_vs_reference": {
                "tpot_speedup": reference["tpot_ms"] / graphed["tpot_ms"],
            },
        }

    prompt_lengths = (64, 96, 128, 64, 96, 128, 160, 192)
    output_lengths = (8, 7, 6, 5, 8, 7, 6, 5)
    mixed_prompts = tuple(
        torch.randint(
            0,
            model_config.vocab_size,
            (length,),
            generator=generator,
            device=device,
        )
        for length in prompt_lengths
    )

    def run_mixed(mode: str) -> dict[str, object]:
        executor = build()
        dispatcher = (
            None
            if mode == "reference_eager"
            else CUDAGraphDecodeDispatcher(
                executor,
                batch_buckets=batch_buckets,
                context_buckets=context_buckets,
                mode="cuda_graph",
            )
        )
        samples_ms: list[float] = []
        final_outputs: tuple[tuple[int, ...], ...] = ()
        for run_index in range(4):
            scheduler = FCFSScheduler(
                executor,
                SchedulerConfig(max_batch_size=16, max_num_tokens=2048),
            )
            engine = ContinuousBatchEngine(
                scheduler,
                decode_dispatcher=dispatcher,
            )
            request_ids: list[str] = []
            for index, (prompt, output_length) in enumerate(
                zip(mixed_prompts, output_lengths)
            ):
                request_id = f"{mode}-{run_index}-{index}"
                request_ids.append(request_id)
                engine.submit(
                    request_id,
                    tuple(int(token) for token in prompt.tolist()),
                    max_new_tokens=output_length,
                )
            synchronize()
            started_at = time.perf_counter()
            engine.run_until_idle(max_iterations=16)
            synchronize()
            elapsed_ms = (time.perf_counter() - started_at) * 1000.0
            final_outputs = tuple(
                tuple(engine.request_state(request_id).generated_token_ids)
                for request_id in request_ids
            )
            if run_index > 0:
                samples_ms.append(elapsed_ms)
        return {
            "mode": mode,
            "e2e_p50_ms": statistics.median(samples_ms),
            "e2e_p95_ms": percentile(samples_ms, 0.95),
            "samples": len(samples_ms),
            "outputs": final_outputs,
            "dispatcher": asdict(dispatcher.metrics()) if dispatcher else None,
        }

    mixed_eager = run_mixed("reference_eager")
    mixed_graph = run_mixed("cuda_graph")
    mixed_outputs_equal = mixed_eager.pop("outputs") == mixed_graph.pop("outputs")
    mixed = {
        "workload": {
            "prompt_lengths": prompt_lengths,
            "output_lengths": output_lengths,
        },
        "reference_eager": mixed_eager,
        "cuda_graph": mixed_graph,
        "outputs_equal": mixed_outputs_equal,
        "e2e_speedup": (
            mixed_eager["e2e_p50_ms"] / mixed_graph["e2e_p50_ms"]
        ),
    }

    result = {
        "environment": {
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "device": str(device),
            "device_name": torch.cuda.get_device_name(device),
            "dtype": args.dtype,
        },
        "model": asdict(model_config),
        "runtime": asdict(runtime),
        "methodology": {
            "warmup_decode_steps": args.warmup,
            "timed_decode_steps": args.steps,
            "prompt_length": 128,
            "active_context_bucket": 256,
            "synthetic_weight_initialization": "normal_std_0.02; norm_weight_1.0",
            "capture_excluded_from_steady_state": True,
            "submission_time_is_async_host_enqueue_time": True,
            "tpot_includes_final_device_synchronization": True,
        },
        "correctness": {
            "b1": correctness(1),
            "b3_to_b4_padding": correctness(3),
        },
        "benchmarks": results,
        "mixed_continuous_batching": mixed,
    }
    output_path = args.output.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
