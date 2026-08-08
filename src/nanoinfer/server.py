"""Build a complete NanoInfer OpenAI-compatible server from HF assets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from .api import create_app
from .config import NanoInferConfig, RuntimeConfig
from .continuous_batching import ContinuousBatchEngine
from .cuda_graph import CUDAGraphDecodeDispatcher
from .executor import ReferenceExecutor
from .huggingface import (
    load_hf_config,
    load_hf_tokenizer,
    load_safetensors_state_dict,
)
from .model import NanoInferModel
from .scheduler import FCFSScheduler, SchedulerConfig
from .serving import AsyncRequestManager, ModelRunner, RequestManagerConfig
from .weights import load_hf_weights_strict

DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


@dataclass(frozen=True)
class ServerComponents:
    app: object
    manager: AsyncRequestManager
    runner: ModelRunner
    tokenizer: object
    model_id: str


def build_hf_server(
    model_path: str | Path,
    *,
    model_id: str | None = None,
    device: str = "cuda:0",
    dtype: str = "bfloat16",
    max_batch_size: int = 4,
    max_sequence_length: int = 256,
    cache_capacity_tokens: int | None = None,
    kv_block_size: int = 16,
    max_num_tokens: int = 512,
    graph_mode: str = "auto",
    decode_grouping: str = "context_bucket",
    prefill_last_token_only: bool = True,
    prefill_chunk_size: int | None = None,
    prefix_cache_capacity_tokens: int = 512,
    greedy_argmax_in_graph: bool = False,
    max_queue_size: int = 128,
    request_timeout_s: float | None = 60.0,
    shutdown_grace_s: float = 30.0,
) -> ServerComponents:
    source = Path(model_path).expanduser().resolve()
    if dtype not in DTYPES:
        raise ValueError(f"unsupported dtype: {dtype!r}")
    if graph_mode not in {"off", "auto", "cuda_graph", "eager_static"}:
        raise ValueError("graph_mode must be off, auto, cuda_graph, or eager_static")
    metadata = load_hf_config(source)
    capacity = cache_capacity_tokens or max_batch_size * max_sequence_length
    runtime = RuntimeConfig(
        device=device,
        dtype=dtype,
        max_batch_size=max_batch_size,
        max_sequence_length=max_sequence_length,
        cache_capacity_tokens=capacity,
        attention_backend="sdpa",
        cache_backend="paged",
        kv_block_size=kv_block_size,
    )
    config = NanoInferConfig(metadata.model, runtime)
    config.validate_for_startup()
    config.validate_environment()
    target_device = torch.device(device)
    model = NanoInferModel(metadata.model).to(
        device=target_device,
        dtype=DTYPES[dtype],
    )
    external_state = load_safetensors_state_dict(source)
    load_hf_weights_strict(
        model,
        external_state,
        allow_floating_dtype_conversion=True,
    )
    del external_state
    model.eval()
    executor = ReferenceExecutor(model, runtime)
    scheduler = FCFSScheduler(
        executor,
        SchedulerConfig(
            max_batch_size=max_batch_size,
            max_num_tokens=max_num_tokens,
        ),
    )
    dispatcher = None
    if graph_mode != "off":
        dispatcher = CUDAGraphDecodeDispatcher(
            executor,
            batch_buckets=_power_buckets(max_batch_size),
            context_buckets=_context_buckets(
                max_sequence_length,
                kv_block_size,
            ),
            mode=graph_mode,
        )
    engine = ContinuousBatchEngine(
        scheduler,
        decode_dispatcher=dispatcher,
        decode_grouping=decode_grouping,
        prefill_last_token_only=prefill_last_token_only,
        prefill_chunk_size=prefill_chunk_size,
        prefix_cache_capacity_tokens=prefix_cache_capacity_tokens,
        greedy_argmax_in_graph=greedy_argmax_in_graph,
    )
    runner = ModelRunner(engine)
    manager = AsyncRequestManager(
        runner,
        config=RequestManagerConfig(
            max_queue_size=max_queue_size,
            default_timeout_s=request_timeout_s,
            shutdown_grace_s=shutdown_grace_s,
        ),
    )
    tokenizer = load_hf_tokenizer(source)
    resolved_model_id = model_id or source.name
    app = create_app(
        manager,
        tokenizer,
        model_id=resolved_model_id,
    )
    return ServerComponents(
        app=app,
        manager=manager,
        runner=runner,
        tokenizer=tokenizer,
        model_id=resolved_model_id,
    )


def _power_buckets(maximum: int) -> tuple[int, ...]:
    result: list[int] = []
    value = 1
    while value < maximum:
        result.append(value)
        value *= 2
    result.append(maximum)
    return tuple(sorted(set(result)))


def _context_buckets(maximum: int, block_size: int) -> tuple[int, ...]:
    result: list[int] = []
    value = block_size
    while value < maximum:
        result.append(value)
        value *= 2
    result.append(maximum)
    if any(bucket % block_size for bucket in result):
        raise ValueError("max_sequence_length must be divisible by kv_block_size")
    return tuple(sorted(set(result)))
