#!/usr/bin/env python3
"""Launch NanoInfer's OpenAI-compatible HTTP server."""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from nanoinfer.server import build_hf_server


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--model-id")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--dtype",
        choices=("float32", "float16", "bfloat16"),
        default="bfloat16",
    )
    parser.add_argument("--max-batch-size", type=int, default=4)
    parser.add_argument("--max-sequence-length", type=int, default=256)
    parser.add_argument("--cache-capacity-tokens", type=int)
    parser.add_argument("--kv-block-size", type=int, default=16)
    parser.add_argument("--max-num-tokens", type=int, default=512)
    parser.add_argument("--prefill-chunk-size", type=int)
    parser.add_argument("--prefix-cache-capacity-tokens", type=int, default=512)
    parser.add_argument("--max-queue-size", type=int, default=128)
    parser.add_argument("--request-timeout", type=float, default=60.0)
    parser.add_argument("--shutdown-grace", type=float, default=30.0)
    parser.add_argument(
        "--graph-mode",
        choices=("off", "auto", "cuda_graph", "eager_static"),
        default="auto",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    components = build_hf_server(
        args.model_path,
        model_id=args.model_id,
        device=args.device,
        dtype=args.dtype,
        max_batch_size=args.max_batch_size,
        max_sequence_length=args.max_sequence_length,
        cache_capacity_tokens=args.cache_capacity_tokens,
        kv_block_size=args.kv_block_size,
        max_num_tokens=args.max_num_tokens,
        prefill_chunk_size=args.prefill_chunk_size,
        prefix_cache_capacity_tokens=args.prefix_cache_capacity_tokens,
        graph_mode=args.graph_mode,
        max_queue_size=args.max_queue_size,
        request_timeout_s=args.request_timeout,
        shutdown_grace_s=args.shutdown_grace,
    )
    uvicorn.run(
        components.app,
        host=args.host,
        port=args.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
