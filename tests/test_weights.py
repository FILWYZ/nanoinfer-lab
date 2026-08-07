from __future__ import annotations

import unittest

import torch

from nanoinfer.config import ModelConfig
from nanoinfer.model import NanoInferModel
from nanoinfer.weights import WeightLoadError, load_minimind_weights_strict


def model_config(*, tie: bool = True) -> ModelConfig:
    return ModelConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=8,
        tie_word_embeddings=tie,
    )


def external_from_candidate(model: NanoInferModel) -> dict[str, torch.Tensor]:
    external: dict[str, torch.Tensor] = {}
    for name, tensor in model.state_dict().items():
        external_name = name.replace("layers.", "blocks.", 1)
        external[external_name] = tensor.detach().clone()
    return external


class StrictLoaderTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(11)
        self.source = NanoInferModel(model_config())
        self.external = external_from_candidate(self.source)

    def test_complete_state_loads_and_preserves_tying(self) -> None:
        target = NanoInferModel(model_config())
        report = load_minimind_weights_strict(target, self.external)
        self.assertTrue(report.ok)
        self.assertEqual(len(report.loaded), len(target.state_dict()))
        self.assertIs(target.lm_head.weight, target.token_embedding.weight)
        for name, expected in self.source.state_dict().items():
            torch.testing.assert_close(target.state_dict()[name], expected)

    def test_missing_key_fails_before_any_target_mutation(self) -> None:
        external = dict(self.external)
        external.pop("blocks.0.mlp.down_proj.weight")
        target = NanoInferModel(model_config())
        before = {name: value.clone() for name, value in target.state_dict().items()}
        with self.assertRaises(WeightLoadError) as context:
            load_minimind_weights_strict(target, external)
        self.assertIn("layers.0.mlp.down_proj.weight", context.exception.report.missing)
        for name, value in target.state_dict().items():
            torch.testing.assert_close(value, before[name])

    def test_unexpected_external_key_is_rejected(self) -> None:
        external = dict(self.external)
        external["optimizer.fake"] = torch.ones(1)
        with self.assertRaises(WeightLoadError) as context:
            load_minimind_weights_strict(NanoInferModel(model_config()), external)
        self.assertIn("optimizer.fake", context.exception.report.unexpected)

    def test_transposed_linear_weight_is_not_reshaped_or_guessed(self) -> None:
        external = dict(self.external)
        name = "blocks.0.mlp.down_proj.weight"
        external[name] = external[name].transpose(0, 1).contiguous()
        with self.assertRaises(WeightLoadError) as context:
            load_minimind_weights_strict(NanoInferModel(model_config()), external)
        self.assertTrue(context.exception.report.shape_mismatches)

    def test_dtype_mismatch_is_rejected_without_allowlist(self) -> None:
        external = {
            name: tensor.double() for name, tensor in self.external.items()
        }
        with self.assertRaises(WeightLoadError) as context:
            load_minimind_weights_strict(NanoInferModel(model_config()), external)
        self.assertTrue(context.exception.report.dtype_mismatches)

    def test_explicit_floating_conversion_is_reported(self) -> None:
        external = {
            name: tensor.double() for name, tensor in self.external.items()
        }
        report = load_minimind_weights_strict(
            NanoInferModel(model_config()),
            external,
            allow_floating_dtype_conversion=True,
        )
        self.assertTrue(report.ok)
        self.assertTrue(report.dtype_conversions)

    def test_tied_source_values_must_agree(self) -> None:
        external = dict(self.external)
        external["lm_head.weight"] = external["lm_head.weight"].clone()
        external["lm_head.weight"][0, 0] += 1.0
        with self.assertRaises(WeightLoadError) as context:
            load_minimind_weights_strict(NanoInferModel(model_config()), external)
        self.assertTrue(context.exception.report.tie_mismatches)


if __name__ == "__main__":
    unittest.main()
