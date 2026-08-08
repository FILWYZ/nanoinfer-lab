from __future__ import annotations

import unittest

from nanoinfer.config import (
    ModelConfig,
    NanoInferConfig,
    RuntimeConfig,
    UnsupportedConfigurationError,
)


def valid_model(**overrides: object) -> ModelConfig:
    values: dict[str, object] = {
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 48,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "max_position_embeddings": 8,
        "rope_theta": 10_000.0,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": True,
        "dropout": 0.0,
    }
    values.update(overrides)
    return ModelConfig(**values)  # type: ignore[arg-type]


def valid_runtime(**overrides: object) -> RuntimeConfig:
    values: dict[str, object] = {
        "device": "cpu",
        "dtype": "float32",
        "max_batch_size": 2,
        "max_sequence_length": 8,
        "cache_capacity_tokens": 16,
        "attention_backend": "eager",
    }
    values.update(overrides)
    return RuntimeConfig(**values)  # type: ignore[arg-type]


class ConfigTest(unittest.TestCase):
    def test_valid_baseline_config(self) -> None:
        config = NanoInferConfig(valid_model(), valid_runtime())
        config.validate_for_startup()
        self.assertEqual(config.model.head_dim, 4)

    def test_bool_is_not_accepted_as_an_integer(self) -> None:
        with self.assertRaisesRegex(TypeError, "vocab_size"):
            valid_model(vocab_size=True).validate_structure()

    def test_head_dim_must_be_even_for_rope(self) -> None:
        with self.assertRaisesRegex(ValueError, "head_dim"):
            valid_model(hidden_size=12, num_attention_heads=4).validate_structure()

    def test_gqa_is_supported_by_startup_matrix(self) -> None:
        model = valid_model(
            hidden_size=32,
            num_attention_heads=8,
            num_key_value_heads=2,
        )
        model.validate_structure()
        NanoInferConfig(model, valid_runtime()).validate_for_startup()

    def test_explicit_attention_head_dim_supports_expanded_q_projection(self) -> None:
        model = valid_model(
            hidden_size=16,
            num_attention_heads=4,
            num_key_value_heads=2,
            attention_head_dim=8,
        )
        model.validate_structure()
        self.assertEqual(model.head_dim, 8)
        self.assertEqual(model.query_projection_size, 32)
        self.assertEqual(model.key_value_projection_size, 16)

    def test_runtime_cannot_exceed_model_position_capacity(self) -> None:
        with self.assertRaisesRegex(ValueError, "position capacity"):
            NanoInferConfig(
                valid_model(),
                valid_runtime(
                    max_sequence_length=9,
                    cache_capacity_tokens=18,
                ),
            ).validate_for_startup()

    def test_fixed_slot_cache_capacity_is_checked(self) -> None:
        with self.assertRaisesRegex(ValueError, "fixed-slot"):
            valid_runtime(cache_capacity_tokens=15).validate_structure()

    def test_paged_cache_allows_pool_overcommit(self) -> None:
        runtime = valid_runtime(
            cache_backend="paged",
            cache_capacity_tokens=8,
            kv_block_size=4,
        )
        runtime.validate_structure()

    def test_paged_cache_requires_one_full_request_and_whole_blocks(self) -> None:
        with self.assertRaisesRegex(ValueError, "paged"):
            valid_runtime(
                cache_backend="paged",
                cache_capacity_tokens=4,
                kv_block_size=4,
            ).validate_structure()
        with self.assertRaisesRegex(ValueError, "divisible"):
            valid_runtime(
                cache_backend="paged",
                cache_capacity_tokens=10,
                kv_block_size=4,
            ).validate_structure()

    def test_unknown_cache_backend_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "cache_backend"):
            valid_runtime(cache_backend="typo").validate_structure()

    def test_cpu_float16_is_rejected_by_support_matrix(self) -> None:
        with self.assertRaisesRegex(UnsupportedConfigurationError, "float16"):
            NanoInferConfig(
                valid_model(),
                valid_runtime(dtype="float16"),
            ).validate_for_startup()

    def test_cpu_bfloat16_is_supported(self) -> None:
        NanoInferConfig(
            valid_model(),
            valid_runtime(dtype="bfloat16"),
        ).validate_for_startup()

    def test_unknown_external_model_config_field_is_rejected(self) -> None:
        values = {
            "vocab_size": 32,
            "hidden_size": 16,
            "intermediate_size": 48,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "max_position_embeddings": 8,
            "typo": 1,
        }
        with self.assertRaisesRegex(ValueError, "unknown"):
            ModelConfig.from_dict_strict(values)

    def test_missing_required_external_model_config_field_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing.*vocab_size"):
            ModelConfig.from_dict_strict(
                {
                    "hidden_size": 16,
                    "intermediate_size": 48,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 4,
                    "max_position_embeddings": 8,
                }
            )


if __name__ == "__main__":
    unittest.main()
