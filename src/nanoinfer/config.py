"""Immutable configuration schemas and startup gates for NanoInfer."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import MISSING, dataclass, fields
from typing import Any, TypeVar


class UnsupportedConfigurationError(ValueError):
    """Raised when a valid model requests features outside the P0 matrix."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = tuple(errors)
        details = "\n".join(f"- {error}" for error in self.errors)
        super().__init__(f"unsupported NanoInfer configuration:\n{details}")


T = TypeVar("T")


def _strict_dataclass_from_dict(cls: type[T], values: Mapping[str, Any]) -> T:
    if not isinstance(values, Mapping):
        raise TypeError(f"{cls.__name__} input must be a mapping")
    expected = {field.name for field in fields(cls)}
    actual = set(values)
    unknown = sorted(actual - expected)
    missing = sorted(
        field.name
        for field in fields(cls)
        if field.name not in values
        and field.default is MISSING
        and field.default_factory is MISSING
    )
    if unknown:
        raise ValueError(f"unknown {cls.__name__} fields: {unknown}")
    if missing:
        raise ValueError(f"missing {cls.__name__} fields: {missing}")
    return cls(**dict(values))


def _validate_positive_int(name: str, value: object) -> None:
    if type(value) is not int:
        raise TypeError(
            f"{name} must be an int, got {type(value).__name__}: {value!r}"
        )
    if value <= 0:
        raise ValueError(f"{name} must be greater than 0, got {value}")


def _validate_positive_real(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    converted = float(value)
    if not math.isfinite(converted) or converted <= 0.0:
        raise ValueError(f"{name} must be finite and greater than 0, got {value}")


@dataclass(frozen=True)
class ModelConfig:
    """Architecture metadata that determines model semantics and shapes."""

    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    max_position_embeddings: int
    rope_theta: float = 10_000.0
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True
    dropout: float = 0.0
    attention_head_dim: int | None = None
    attention_bias: bool = False
    qk_norm: bool = False
    rope_style: str = "interleaved"

    @property
    def head_dim(self) -> int:
        if self.attention_head_dim is not None:
            return self.attention_head_dim
        return self.hidden_size // self.num_attention_heads

    @property
    def query_projection_size(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def key_value_projection_size(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @classmethod
    def from_dict_strict(cls, values: Mapping[str, Any]) -> ModelConfig:
        return _strict_dataclass_from_dict(cls, values)

    @classmethod
    def from_minimind(
        cls,
        config: Mapping[str, Any],
        model_options: Mapping[str, Any],
    ) -> ModelConfig:
        required_config = {
            "vocab_size",
            "hidden_size",
            "num_heads",
            "num_layers",
            "intermediate_size",
            "max_seq_len",
        }
        required_options = {
            "norm_eps",
            "dropout",
            "rope_base",
            "tie_embeddings",
        }
        missing_config = sorted(required_config - set(config))
        missing_options = sorted(required_options - set(model_options))
        if missing_config or missing_options:
            raise ValueError(
                "MiniMind metadata is incomplete: "
                f"config_missing={missing_config}, "
                f"options_missing={missing_options}"
            )
        unknown_config = sorted(set(config) - required_config)
        unknown_options = sorted(set(model_options) - required_options)
        if unknown_config or unknown_options:
            raise ValueError(
                "MiniMind metadata contains unknown fields: "
                f"config_unknown={unknown_config}, "
                f"options_unknown={unknown_options}"
            )
        return cls(
            vocab_size=config["vocab_size"],
            hidden_size=config["hidden_size"],
            intermediate_size=config["intermediate_size"],
            num_hidden_layers=config["num_layers"],
            num_attention_heads=config["num_heads"],
            num_key_value_heads=config["num_heads"],
            max_position_embeddings=config["max_seq_len"],
            rope_theta=model_options["rope_base"],
            rms_norm_eps=model_options["norm_eps"],
            tie_word_embeddings=model_options["tie_embeddings"],
            dropout=model_options["dropout"],
        )

    def validate_structure(self) -> None:
        for name in (
            "vocab_size",
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "max_position_embeddings",
        ):
            _validate_positive_int(name, getattr(self, name))
        if (
            self.attention_head_dim is None
            and self.hidden_size % self.num_attention_heads != 0
        ):
            raise ValueError(
                "hidden_size must be divisible by num_attention_heads, "
                f"got C={self.hidden_size}, Hq={self.num_attention_heads}"
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                "num_attention_heads must be divisible by num_key_value_heads, "
                f"got Hq={self.num_attention_heads}, "
                f"Hkv={self.num_key_value_heads}"
            )
        if self.attention_head_dim is not None:
            _validate_positive_int("attention_head_dim", self.attention_head_dim)
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {self.head_dim}")
        _validate_positive_real("rope_theta", self.rope_theta)
        _validate_positive_real("rms_norm_eps", self.rms_norm_eps)
        if type(self.tie_word_embeddings) is not bool:
            raise TypeError("tie_word_embeddings must be a bool")
        if isinstance(self.dropout, bool) or not isinstance(
            self.dropout, (int, float)
        ):
            raise TypeError("dropout must be a real number")
        if not math.isfinite(float(self.dropout)) or not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must satisfy 0 <= dropout < 1")
        if type(self.attention_bias) is not bool:
            raise TypeError("attention_bias must be a bool")
        if type(self.qk_norm) is not bool:
            raise TypeError("qk_norm must be a bool")
        if self.rope_style not in {"interleaved", "half"}:
            raise ValueError("rope_style must be 'interleaved' or 'half'")


@dataclass(frozen=True)
class RuntimeConfig:
    """Execution policy and capacity independent of checkpoint shapes."""

    device: str
    dtype: str
    max_batch_size: int
    max_sequence_length: int
    cache_capacity_tokens: int
    attention_backend: str = "eager"
    cache_backend: str = "fixed"
    kv_block_size: int = 16

    @classmethod
    def from_dict_strict(cls, values: Mapping[str, Any]) -> RuntimeConfig:
        return _strict_dataclass_from_dict(cls, values)

    def validate_structure(self) -> None:
        if not isinstance(self.device, str) or not self.device:
            raise TypeError("device must be a non-empty string")
        if not isinstance(self.dtype, str) or not self.dtype:
            raise TypeError("dtype must be a non-empty string")
        if not isinstance(self.attention_backend, str) or not self.attention_backend:
            raise TypeError("attention_backend must be a non-empty string")
        if self.cache_backend not in {"fixed", "paged"}:
            raise ValueError("cache_backend must be 'fixed' or 'paged'")
        for name in (
            "max_batch_size",
            "max_sequence_length",
            "cache_capacity_tokens",
            "kv_block_size",
        ):
            _validate_positive_int(name, getattr(self, name))

        if self.cache_backend == "fixed":
            required_tokens = self.max_batch_size * self.max_sequence_length
            cache_kind = "fixed-slot"
        else:
            required_tokens = self.max_sequence_length
            cache_kind = "paged"
        if self.cache_capacity_tokens < required_tokens:
            raise ValueError(
                f"cache_capacity_tokens cannot satisfy the declared {cache_kind} "
                f"capacity: got {self.cache_capacity_tokens}, "
                f"required_at_least={required_tokens}"
            )
        if (
            self.cache_backend == "paged"
            and self.cache_capacity_tokens % self.kv_block_size != 0
        ):
            raise ValueError(
                "paged cache_capacity_tokens must be divisible by kv_block_size"
            )

    @property
    def device_type(self) -> str:
        return self.device.split(":", maxsplit=1)[0]


@dataclass(frozen=True)
class NanoInferConfig:
    model: ModelConfig
    runtime: RuntimeConfig

    def validate_structure(self) -> None:
        if not isinstance(self.model, ModelConfig):
            raise TypeError("model must be a ModelConfig")
        if not isinstance(self.runtime, RuntimeConfig):
            raise TypeError("runtime must be a RuntimeConfig")
        self.model.validate_structure()
        self.runtime.validate_structure()
        if self.runtime.max_sequence_length > self.model.max_position_embeddings:
            raise ValueError(
                "runtime max_sequence_length exceeds model position capacity: "
                f"{self.runtime.max_sequence_length} > "
                f"{self.model.max_position_embeddings}"
            )

    def support_errors(self) -> list[str]:
        errors: list[str] = []
        model = self.model
        runtime = self.runtime
        if float(model.dropout) != 0.0:
            errors.append(
                f"inference-only P0 requires dropout=0.0, got {model.dropout}"
            )

        allowed_dtypes = {
            "cpu": {"float32", "bfloat16"},
            "cuda": {"float32", "float16", "bfloat16"},
        }
        allowed_backends = {
            "cpu": {"eager", "sdpa"},
            "cuda": {"eager", "sdpa"},
        }
        device_type = runtime.device_type
        if device_type not in allowed_dtypes:
            errors.append(f"unsupported device type: {device_type!r}")
        else:
            if runtime.dtype not in allowed_dtypes[device_type]:
                errors.append(
                    f"dtype={runtime.dtype!r} is unsupported on "
                    f"device={device_type!r}"
                )
            if runtime.attention_backend not in allowed_backends[device_type]:
                errors.append(
                    f"attention_backend={runtime.attention_backend!r} is "
                    f"unsupported on device={device_type!r}"
                )
        return errors

    def validate_for_startup(self) -> None:
        self.validate_structure()
        errors = self.support_errors()
        if errors:
            raise UnsupportedConfigurationError(errors)

    def validate_environment(self) -> None:
        """Probe dynamic capabilities only after pure configuration gates."""
        import torch

        device = torch.device(self.runtime.device)
        if device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA was requested but torch.cuda is unavailable")
            index = torch.cuda.current_device() if device.index is None else device.index
            if index < 0 or index >= torch.cuda.device_count():
                raise RuntimeError(
                    f"requested CUDA device index {index} is unavailable; "
                    f"device_count={torch.cuda.device_count()}"
                )
