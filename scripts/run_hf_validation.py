#!/usr/bin/env python3
"""Validate a local HF Qwen/Llama checkpoint against Transformers logits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from nanoinfer.cache import KVCacheStorage
from nanoinfer.config import NanoInferConfig, RuntimeConfig
from nanoinfer.huggingface import (
    load_hf_config,
    load_hf_tokenizer,
    load_safetensors_state_dict,
)
from nanoinfer.model import NanoInferModel
from nanoinfer.weights import load_hf_weights_strict


DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def tensor_error(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, float]:
    difference = (actual.float() - expected.float()).abs()
    return {
        "max_abs_error": float(difference.max().item()),
        "mean_abs_error": float(difference.mean().item()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=tuple(DTYPES), default="bfloat16")
    parser.add_argument("--prompt", default="用一句话解释 KV Cache。")
    parser.add_argument("--max-sequence-length", type=int, default=256)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()

    metadata = load_hf_config(arguments.model_path)
    runtime = RuntimeConfig(
        device=arguments.device,
        dtype=arguments.dtype,
        max_batch_size=1,
        max_sequence_length=arguments.max_sequence_length,
        cache_capacity_tokens=arguments.max_sequence_length,
        attention_backend="eager",
    )
    config = NanoInferConfig(metadata.model, runtime)
    config.validate_for_startup()
    config.validate_environment()

    dtype = DTYPES[arguments.dtype]
    device = torch.device(arguments.device)
    tokenizer = load_hf_tokenizer(arguments.model_path)
    token_ids = tokenizer.encode(arguments.prompt, add_special_tokens=False)
    if not token_ids:
        raise RuntimeError("prompt encoded to an empty token sequence")
    if len(token_ids) + 1 > arguments.max_sequence_length:
        raise RuntimeError("prompt exceeds the validation sequence capacity")
    input_ids = torch.tensor([token_ids], device=device, dtype=torch.long)

    candidate = NanoInferModel(metadata.model).to(device=device, dtype=dtype).eval()
    external_state = load_safetensors_state_dict(arguments.model_path)
    load_report = load_hf_weights_strict(
        candidate,
        external_state,
        allow_floating_dtype_conversion=True,
    )
    del external_state

    try:
        from transformers import AutoModelForCausalLM
    except ImportError as error:
        raise RuntimeError("Transformers is required for the validation oracle") from error
    oracle = AutoModelForCausalLM.from_pretrained(
        str(arguments.model_path),
        local_files_only=True,
        dtype=dtype,
    ).to(device).eval()

    cache = KVCacheStorage(
        metadata.model,
        runtime,
        device=device,
        dtype=dtype,
    )
    slots = cache.lease(1)
    with torch.inference_mode():
        full_logits = candidate.forward_full_prefix(
            input_ids,
            attention_backend="eager",
        )
        cached_prefill = candidate.forward_with_cache(
            input_ids,
            cache,
            slots,
            attention_backend="eager",
        )
        oracle_logits = oracle(input_ids=input_ids, use_cache=False).logits
        next_token = oracle_logits[:, -1].argmax(dim=-1, keepdim=True)
        cached_decode = candidate.forward_with_cache(
            next_token,
            cache,
            slots,
            attention_backend="eager",
        )
        extended = torch.cat((input_ids, next_token), dim=1)
        extended_full = candidate.forward_full_prefix(
            extended,
            attention_backend="eager",
        )
        extended_oracle = oracle(input_ids=extended, use_cache=False).logits

    prefill_oracle_error = tensor_error(
        full_logits[:, -1],
        oracle_logits[:, -1],
    )
    cached_prefill_error = tensor_error(cached_prefill, full_logits)
    cached_decode_error = tensor_error(
        cached_decode[:, -1],
        extended_full[:, -1],
    )
    decode_oracle_error = tensor_error(
        cached_decode[:, -1],
        extended_oracle[:, -1],
    )
    max_tolerance = 5e-5 if dtype == torch.float32 else 0.5
    mean_tolerance = 1e-5 if dtype == torch.float32 else 0.05
    prefill_argmax_equal = bool(
        torch.equal(
            full_logits[:, -1].argmax(dim=-1),
            oracle_logits[:, -1].argmax(dim=-1),
        )
    )
    decode_argmax_equal = bool(
        torch.equal(
            cached_decode[:, -1].argmax(dim=-1),
            extended_oracle[:, -1].argmax(dim=-1),
        )
    )
    error_reports = (
        prefill_oracle_error,
        cached_prefill_error,
        cached_decode_error,
        decode_oracle_error,
    )
    numerical_contract_passed = all(
        report["max_abs_error"] <= max_tolerance
        and report["mean_abs_error"] <= mean_tolerance
        for report in error_reports
    )
    result = {
        "model_type": metadata.model_type,
        "architectures": metadata.architectures,
        "device": arguments.device,
        "dtype": arguments.dtype,
        "prompt_tokens": len(token_ids),
        "loaded_tensors": len(load_report.loaded),
        "tolerances": {
            "max_abs_error": max_tolerance,
            "mean_abs_error": mean_tolerance,
        },
        "prefill_vs_transformers": prefill_oracle_error,
        "prefill_argmax_equal": prefill_argmax_equal,
        "cached_prefill_vs_full": cached_prefill_error,
        "cached_decode_vs_full": cached_decode_error,
        "decode_vs_transformers": decode_oracle_error,
        "decode_argmax_equal": decode_argmax_equal,
        "numerical_contract_passed": numerical_contract_passed,
        "passed": (
            numerical_contract_passed
            and prefill_argmax_equal
            and decode_argmax_equal
        ),
        "next_token_id": int(next_token.item()),
        "next_token_text": tokenizer.decode(next_token[0].tolist()),
    }
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    print(rendered)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(rendered + "\n", encoding="utf-8")
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
