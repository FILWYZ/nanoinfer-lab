from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import torch

from nanoinfer.config import ModelConfig, RuntimeConfig
from nanoinfer.cache import KVCacheStorage
from nanoinfer.huggingface import (
    HuggingFaceAssetError,
    adapt_hf_config,
    discover_safetensor_files,
    load_hf_config,
    load_safetensors_state_dict,
)
from nanoinfer.model import NanoInferModel
from nanoinfer.weights import load_hf_weights_strict


QWEN25_CONFIG = {
    "architectures": ["Qwen2ForCausalLM"],
    "attention_dropout": 0.0,
    "bos_token_id": 151643,
    "eos_token_id": 151643,
    "hidden_act": "silu",
    "hidden_size": 896,
    "intermediate_size": 4864,
    "max_position_embeddings": 32768,
    "model_type": "qwen2",
    "num_attention_heads": 14,
    "num_hidden_layers": 24,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1_000_000.0,
    "tie_word_embeddings": True,
    "torch_dtype": "bfloat16",
    "use_sliding_window": False,
    "vocab_size": 151936,
}

QWEN3_CONFIG = {
    "architectures": ["Qwen3ForCausalLM"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": 151643,
    "eos_token_id": 151645,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 1024,
    "intermediate_size": 3072,
    "max_position_embeddings": 40960,
    "model_type": "qwen3",
    "num_attention_heads": 16,
    "num_hidden_layers": 28,
    "num_key_value_heads": 8,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1_000_000,
    "tie_word_embeddings": True,
    "torch_dtype": "bfloat16",
    "use_sliding_window": False,
    "vocab_size": 151936,
}


def tiny_qwen3_config(*, num_key_value_heads: int = 2) -> ModelConfig:
    return ModelConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=num_key_value_heads,
        max_position_embeddings=16,
        tie_word_embeddings=True,
        attention_head_dim=8,
        attention_bias=False,
        qk_norm=True,
        rope_style="half",
    )


def hf_state_from_model(model: NanoInferModel) -> dict[str, torch.Tensor]:
    state = model.state_dict()
    result = {
        "model.embed_tokens.weight": state["token_embedding.weight"].clone(),
        "model.norm.weight": state["final_norm.weight"].clone(),
    }
    q_size = model.config.query_projection_size
    kv_size = model.config.key_value_projection_size
    for layer_index in range(model.config.num_hidden_layers):
        source = f"layers.{layer_index}"
        target = f"model.layers.{layer_index}"
        qkv = state[f"{source}.attention.qkv_proj.weight"]
        query, key, value = qkv.split((q_size, kv_size, kv_size), dim=0)
        result.update(
            {
                f"{target}.input_layernorm.weight": state[
                    f"{source}.attention_norm.weight"
                ].clone(),
                f"{target}.self_attn.q_proj.weight": query.clone(),
                f"{target}.self_attn.k_proj.weight": key.clone(),
                f"{target}.self_attn.v_proj.weight": value.clone(),
                f"{target}.self_attn.o_proj.weight": state[
                    f"{source}.attention.output_proj.weight"
                ].clone(),
                f"{target}.self_attn.q_norm.weight": state[
                    f"{source}.attention.query_norm.weight"
                ].clone(),
                f"{target}.self_attn.k_norm.weight": state[
                    f"{source}.attention.key_norm.weight"
                ].clone(),
                f"{target}.post_attention_layernorm.weight": state[
                    f"{source}.mlp_norm.weight"
                ].clone(),
                f"{target}.mlp.down_proj.weight": state[
                    f"{source}.mlp.down_proj.weight"
                ].clone(),
            }
        )
        gate_up = state[f"{source}.mlp.gate_up_proj.weight"]
        gate, up = gate_up.chunk(2, dim=0)
        result[f"{target}.mlp.gate_proj.weight"] = gate.clone()
        result[f"{target}.mlp.up_proj.weight"] = up.clone()
    return result


class HFConfigTest(unittest.TestCase):
    def test_qwen25_official_config_defaults_attention_bias(self) -> None:
        metadata = adapt_hf_config(QWEN25_CONFIG)
        self.assertEqual(metadata.model_type, "qwen2")
        self.assertEqual(metadata.model.num_attention_heads, 14)
        self.assertEqual(metadata.model.num_key_value_heads, 2)
        self.assertTrue(metadata.model.attention_bias)
        self.assertEqual(metadata.model.rope_style, "half")

    def test_qwen3_official_config_preserves_explicit_head_dim(self) -> None:
        metadata = adapt_hf_config(QWEN3_CONFIG)
        self.assertEqual(metadata.model.head_dim, 128)
        self.assertEqual(metadata.model.query_projection_size, 2048)
        self.assertEqual(metadata.model.key_value_projection_size, 1024)
        self.assertTrue(metadata.model.qk_norm)
        self.assertEqual(metadata.eos_token_ids, (151645,))

    def test_loads_config_json_from_model_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            (path / "config.json").write_text(
                json.dumps(QWEN25_CONFIG),
                encoding="utf-8",
            )
            self.assertEqual(load_hf_config(path).model.hidden_size, 896)

    def test_rejects_unsupported_sliding_window_semantics(self) -> None:
        config = dict(QWEN25_CONFIG, use_sliding_window=True)
        with self.assertRaisesRegex(HuggingFaceAssetError, "sliding-window"):
            adapt_hf_config(config)


class SafetensorDiscoveryTest(unittest.TestCase):
    def test_loads_single_safetensors_file(self) -> None:
        try:
            from safetensors.torch import save_file
        except ImportError:
            self.skipTest("optional safetensors dependency is not installed")
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "model.safetensors"
            expected = torch.arange(6, dtype=torch.float32).reshape(2, 3)
            save_file({"weight": expected}, str(path))
            actual = load_safetensors_state_dict(path)
            torch.testing.assert_close(actual["weight"], expected)

    def test_discovers_and_validates_sharded_index(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            first = path / "model-00001-of-00002.safetensors"
            second = path / "model-00002-of-00002.safetensors"
            first.touch()
            second.touch()
            (path / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "a": first.name,
                            "b": second.name,
                        }
                    }
                ),
                encoding="utf-8",
            )
            files, names = discover_safetensor_files(path)
            self.assertEqual(files, (first.resolve(), second.resolve()))
            self.assertEqual(names, ("a", "b"))

    def test_index_cannot_escape_model_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            outside = path.parent / "outside.safetensors"
            outside.touch()
            self.addCleanup(outside.unlink, missing_ok=True)
            (path / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"a": "../outside.safetensors"}}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(HuggingFaceAssetError, "escapes"):
                discover_safetensor_files(path)


class HFWeightAndGQATest(unittest.TestCase):
    def test_qwen3_adapter_loads_split_weights_and_tied_head(self) -> None:
        torch.manual_seed(17)
        source = NanoInferModel(tiny_qwen3_config())
        external = hf_state_from_model(source)
        target = NanoInferModel(tiny_qwen3_config())
        report = load_hf_weights_strict(target, external)
        self.assertTrue(report.ok)
        self.assertTrue(any("concat" in item for item in report.transforms))
        for name, expected in source.state_dict().items():
            torch.testing.assert_close(target.state_dict()[name], expected)

    def test_gqa_cached_decode_matches_full_prefix(self) -> None:
        torch.manual_seed(23)
        config = tiny_qwen3_config()
        model = NanoInferModel(config).eval()
        runtime = RuntimeConfig(
            device="cpu",
            dtype="float32",
            max_batch_size=1,
            max_sequence_length=16,
            cache_capacity_tokens=16,
            attention_backend="eager",
        )
        cache = KVCacheStorage(
            config,
            runtime,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        slots = cache.lease(1)
        prompt = torch.tensor([[1, 5, 9]], dtype=torch.long)
        next_token = torch.tensor([[3]], dtype=torch.long)
        model.forward_with_cache(
            prompt,
            cache,
            slots,
            attention_backend="eager",
        )
        cached = model.forward_with_cache(
            next_token,
            cache,
            slots,
            attention_backend="eager",
        )
        full = model.forward_full_prefix(
            torch.cat((prompt, next_token), dim=1),
            attention_backend="eager",
        )
        torch.testing.assert_close(cached[:, -1], full[:, -1], atol=1e-5, rtol=1e-5)

    def test_mqa_cached_decode_matches_full_prefix(self) -> None:
        torch.manual_seed(37)
        config = tiny_qwen3_config(num_key_value_heads=1)
        model = NanoInferModel(config).eval()
        runtime = RuntimeConfig(
            device="cpu",
            dtype="float32",
            max_batch_size=1,
            max_sequence_length=16,
            cache_capacity_tokens=16,
            attention_backend="sdpa",
        )
        cache = KVCacheStorage(
            config,
            runtime,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        slots = cache.lease(1)
        prompt = torch.tensor([[2, 6, 10]], dtype=torch.long)
        next_token = torch.tensor([[4]], dtype=torch.long)
        model.forward_with_cache(
            prompt,
            cache,
            slots,
            attention_backend="sdpa",
        )
        cached = model.forward_with_cache(
            next_token,
            cache,
            slots,
            attention_backend="sdpa",
        )
        full = model.forward_full_prefix(
            torch.cat((prompt, next_token), dim=1),
            attention_backend="sdpa",
        )
        torch.testing.assert_close(cached[:, -1], full[:, -1], atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
