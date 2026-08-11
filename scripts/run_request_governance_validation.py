#!/usr/bin/env python3
"""Exercise cancellation, timeout, backpressure, failure, and shutdown cleanup."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict
from pathlib import Path
from unittest import mock

import torch

from nanoinfer.config import ModelConfig, RuntimeConfig
from nanoinfer.continuous_batching import ContinuousBatchEngine
from nanoinfer.executor import ReferenceExecutor
from nanoinfer.model import NanoInferModel
from nanoinfer.scheduler import FCFSScheduler, SchedulerConfig
from nanoinfer.serving import (
    AsyncRequestManager,
    ModelRunner,
    RequestCancelledError,
    RequestManagerConfig,
    RequestQueueFullError,
    RequestTimeoutError,
    ServingRequestError,
)


def build_manager(config: RequestManagerConfig) -> AsyncRequestManager:
    model_config = ModelConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    runtime = RuntimeConfig(
        device="cpu",
        dtype="float32",
        max_batch_size=4,
        max_sequence_length=64,
        cache_capacity_tokens=128,
        attention_backend="sdpa",
        cache_backend="paged",
        kv_block_size=4,
    )
    executor = ReferenceExecutor(NanoInferModel(model_config).eval(), runtime)
    scheduler = FCFSScheduler(
        executor,
        SchedulerConfig(max_batch_size=4, max_num_tokens=64),
    )
    return AsyncRequestManager(
        ModelRunner(ContinuousBatchEngine(scheduler)),
        config=config,
    )


def cleanup_state(manager: AsyncRequestManager) -> dict[str, object]:
    cache = manager.runner.engine.executor.cache.metrics()
    scheduler = manager.runner.engine.scheduler.snapshot()
    return {
        "manager": asdict(manager.snapshot()),
        "allocated_blocks": cache.allocated_blocks,
        "used_tokens": cache.used_tokens,
        "reserved_kv_tokens": scheduler.reserved_kv_tokens,
        "clean": (
            cache.allocated_blocks == 0
            and cache.used_tokens == 0
            and scheduler.reserved_kv_tokens == 0
        ),
    }


async def validate() -> dict[str, object]:
    results: dict[str, object] = {}

    manager = build_manager(RequestManagerConfig(default_timeout_s=60.0))
    await manager.start()
    handle = await manager.submit((1, 2), max_new_tokens=40)
    cancelled = await manager.cancel(handle.request_id, "validation cancellation")
    try:
        await handle.result()
        cancellation_error = None
    except RequestCancelledError as error:
        cancellation_error = str(error)
    results["cancellation"] = {
        "cancelled": cancelled,
        "error": cancellation_error,
        "cleanup": cleanup_state(manager),
    }
    await manager.shutdown()

    manager = build_manager(
        RequestManagerConfig(default_timeout_s=0.001, max_queue_size=4)
    )
    await manager.start()
    handle = await manager.submit((1, 2, 3), max_new_tokens=20)
    try:
        await handle.result()
        timeout_error = None
    except RequestTimeoutError as error:
        timeout_error = str(error)
    results["timeout"] = {
        "error": timeout_error,
        "cleanup": cleanup_state(manager),
    }
    await manager.shutdown()

    manager = build_manager(
        RequestManagerConfig(default_timeout_s=60.0, max_queue_size=1)
    )
    await manager.start()
    original_step = manager.runner.step

    def slow_step() -> None:
        time.sleep(0.02)
        original_step()

    with mock.patch.object(manager.runner, "step", side_effect=slow_step):
        handle = await manager.submit((1, 2), max_new_tokens=20)
        try:
            await manager.submit((3, 4), max_new_tokens=2)
            rejection_error = None
        except RequestQueueFullError as error:
            rejection_error = str(error)
        await manager.cancel(handle.request_id, "backpressure cleanup")
        try:
            await handle.result()
        except RequestCancelledError:
            pass
    results["backpressure"] = {
        "error": rejection_error,
        "cleanup": cleanup_state(manager),
    }
    await manager.shutdown()

    manager = build_manager(RequestManagerConfig(default_timeout_s=60.0))
    await manager.start()
    executor = manager.runner.engine.executor
    with mock.patch.object(
        executor,
        "decode",
        side_effect=RuntimeError("injected governance decode failure"),
    ):
        handle = await manager.submit((1, 2), max_new_tokens=3)
        try:
            await handle.result()
            failure_error = None
        except ServingRequestError as error:
            failure_error = str(error)
    results["execution_failure"] = {
        "error": failure_error,
        "cleanup": cleanup_state(manager),
    }
    await manager.shutdown()

    manager = build_manager(
        RequestManagerConfig(
            default_timeout_s=60.0,
            shutdown_grace_s=0.001,
        )
    )
    await manager.start()
    original_step = manager.runner.step
    with mock.patch.object(manager.runner, "step", side_effect=slow_step):
        handle = await manager.submit((1, 2), max_new_tokens=40)
        await manager.shutdown()
        try:
            await handle.result()
            shutdown_error = None
        except RequestCancelledError as error:
            shutdown_error = str(error)
    results["graceful_shutdown"] = {
        "error": shutdown_error,
        "cleanup": cleanup_state(manager),
    }

    passed = (
        cancellation_error is not None
        and timeout_error is not None
        and rejection_error is not None
        and failure_error is not None
        and shutdown_error is not None
        and all(result["cleanup"]["clean"] for result in results.values())
    )
    return {"passed": passed, "scenarios": results}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = asyncio.run(validate())
    result["environment"] = {
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device_name": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        ),
    }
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
