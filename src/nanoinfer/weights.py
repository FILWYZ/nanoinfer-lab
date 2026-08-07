"""Canonical MiniMind adapter and transactional strict weight loader."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping

import torch

from .model import NanoInferModel


@dataclass(frozen=True)
class AdaptedWeights:
    tensors: Mapping[str, torch.Tensor]
    consumed_external: tuple[str, ...]
    unexpected_external: tuple[str, ...]
    collisions: tuple[str, ...]
    transforms: tuple[str, ...]


@dataclass(frozen=True)
class LoadReport:
    loaded: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    unexpected: tuple[str, ...] = ()
    mapping_collisions: tuple[str, ...] = ()
    shape_mismatches: tuple[str, ...] = ()
    dtype_mismatches: tuple[str, ...] = ()
    dtype_conversions: tuple[str, ...] = ()
    tie_mismatches: tuple[str, ...] = ()
    transforms: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not any(
            (
                self.missing,
                self.unexpected,
                self.mapping_collisions,
                self.shape_mismatches,
                self.dtype_mismatches,
                self.tie_mismatches,
            )
        )

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["ok"] = self.ok
        return result


class WeightLoadError(RuntimeError):
    def __init__(self, report: LoadReport) -> None:
        self.report = report
        failures: list[str] = []
        for field in (
            "missing",
            "unexpected",
            "mapping_collisions",
            "shape_mismatches",
            "dtype_mismatches",
            "tie_mismatches",
        ):
            values = getattr(report, field)
            if values:
                failures.append(f"{field}={list(values)}")
        super().__init__("strict weight loading failed: " + "; ".join(failures))


def minimind_name_mapping(num_layers: int) -> dict[str, str]:
    mapping = {
        "token_embedding.weight": "token_embedding.weight",
        "final_norm.weight": "final_norm.weight",
        "lm_head.weight": "lm_head.weight",
    }
    for layer_index in range(num_layers):
        external_prefix = f"blocks.{layer_index}"
        canonical_prefix = f"layers.{layer_index}"
        mapping.update(
            {
                f"{external_prefix}.attention_norm.weight": (
                    f"{canonical_prefix}.attention_norm.weight"
                ),
                f"{external_prefix}.attention.qkv_proj.weight": (
                    f"{canonical_prefix}.attention.qkv_proj.weight"
                ),
                f"{external_prefix}.attention.output_proj.weight": (
                    f"{canonical_prefix}.attention.output_proj.weight"
                ),
                f"{external_prefix}.mlp_norm.weight": (
                    f"{canonical_prefix}.mlp_norm.weight"
                ),
                f"{external_prefix}.mlp.gate_up_proj.weight": (
                    f"{canonical_prefix}.mlp.gate_up_proj.weight"
                ),
                f"{external_prefix}.mlp.down_proj.weight": (
                    f"{canonical_prefix}.mlp.down_proj.weight"
                ),
            }
        )
    return mapping


def adapt_minimind_state_dict(
    external_state: Mapping[str, torch.Tensor],
    *,
    num_layers: int,
) -> AdaptedWeights:
    if not isinstance(external_state, Mapping):
        raise TypeError("external_state must be a mapping")
    if type(num_layers) is not int or num_layers <= 0:
        raise ValueError("num_layers must be a positive int")

    mapping = minimind_name_mapping(num_layers)
    canonical: dict[str, torch.Tensor] = {}
    consumed: list[str] = []
    collisions: list[str] = []
    transforms: list[str] = []
    for external_name, canonical_name in mapping.items():
        if external_name not in external_state:
            continue
        tensor = external_state[external_name]
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"weight {external_name!r} must be a torch.Tensor")
        if canonical_name in canonical:
            collisions.append(
                f"{external_name!r} maps to occupied key {canonical_name!r}"
            )
            continue
        canonical[canonical_name] = tensor
        consumed.append(external_name)
        if external_name != canonical_name:
            transforms.append(f"rename {external_name} -> {canonical_name}")

    unexpected = sorted(set(external_state) - set(consumed))
    return AdaptedWeights(
        tensors=canonical,
        consumed_external=tuple(sorted(consumed)),
        unexpected_external=tuple(unexpected),
        collisions=tuple(collisions),
        transforms=tuple(transforms),
    )


def load_canonical_weights_strict(
    model: NanoInferModel,
    adapted: AdaptedWeights,
    *,
    allow_floating_dtype_conversion: bool = False,
) -> LoadReport:
    if not isinstance(model, NanoInferModel):
        raise TypeError("model must be a NanoInferModel")
    if not isinstance(adapted, AdaptedWeights):
        raise TypeError("adapted must be AdaptedWeights")
    if type(allow_floating_dtype_conversion) is not bool:
        raise TypeError("allow_floating_dtype_conversion must be a bool")

    target_state = model.state_dict()
    expected_names = set(target_state)
    actual_names = set(adapted.tensors)
    missing = tuple(sorted(expected_names - actual_names))
    unexpected = tuple(
        sorted(set(adapted.unexpected_external) | (actual_names - expected_names))
    )
    shape_mismatches: list[str] = []
    dtype_mismatches: list[str] = []
    dtype_conversions: list[str] = []
    tie_mismatches: list[str] = []

    for name in sorted(expected_names & actual_names):
        source = adapted.tensors[name]
        target = target_state[name]
        if tuple(source.shape) != tuple(target.shape):
            shape_mismatches.append(
                f"{name}: expected={tuple(target.shape)}, actual={tuple(source.shape)}"
            )
            continue
        if source.dtype != target.dtype:
            if (
                allow_floating_dtype_conversion
                and source.is_floating_point()
                and target.is_floating_point()
            ):
                dtype_conversions.append(
                    f"{name}: {source.dtype} -> {target.dtype}"
                )
            else:
                dtype_mismatches.append(
                    f"{name}: expected={target.dtype}, actual={source.dtype}"
                )

    embedding_name = "token_embedding.weight"
    head_name = "lm_head.weight"
    if model.config.tie_word_embeddings:
        if model.lm_head.weight is not model.token_embedding.weight:
            tie_mismatches.append("target embedding and lm_head do not share a Parameter")
        if embedding_name in adapted.tensors and head_name in adapted.tensors:
            embedding = adapted.tensors[embedding_name]
            head = adapted.tensors[head_name]
            if tuple(embedding.shape) == tuple(head.shape) and not torch.equal(
                embedding.detach().cpu(),
                head.detach().cpu(),
            ):
                tie_mismatches.append(
                    "source embedding and lm_head values disagree while tying is enabled"
                )
    elif model.lm_head.weight is model.token_embedding.weight:
        tie_mismatches.append("target unexpectedly ties embedding and lm_head")

    report = LoadReport(
        missing=missing,
        unexpected=unexpected,
        mapping_collisions=adapted.collisions,
        shape_mismatches=tuple(shape_mismatches),
        dtype_mismatches=tuple(dtype_mismatches),
        dtype_conversions=tuple(dtype_conversions),
        tie_mismatches=tuple(tie_mismatches),
        transforms=adapted.transforms,
    )
    if not report.ok:
        raise WeightLoadError(report)

    # Prepare every tensor before mutating the model. This makes logical
    # validation transactional and prevents partially loaded models on errors.
    prepared = {
        name: adapted.tensors[name].to(
            device=target_state[name].device,
            dtype=target_state[name].dtype,
        )
        for name in sorted(expected_names)
    }
    copied_storages: set[int] = set()
    with torch.no_grad():
        for name in sorted(expected_names):
            target = target_state[name]
            storage_pointer = target.untyped_storage().data_ptr()
            if storage_pointer in copied_storages:
                continue
            target.copy_(prepared[name])
            copied_storages.add(storage_pointer)

    return LoadReport(
        loaded=tuple(sorted(expected_names)),
        dtype_conversions=tuple(dtype_conversions),
        transforms=adapted.transforms,
    )


def load_minimind_weights_strict(
    model: NanoInferModel,
    external_state: Mapping[str, torch.Tensor],
    *,
    allow_floating_dtype_conversion: bool = False,
) -> LoadReport:
    adapted = adapt_minimind_state_dict(
        external_state,
        num_layers=model.config.num_hidden_layers,
    )
    return load_canonical_weights_strict(
        model,
        adapted,
        allow_floating_dtype_conversion=allow_floating_dtype_conversion,
    )
