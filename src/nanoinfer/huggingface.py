"""Hugging Face asset adapters with explicit, auditable contracts."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .config import ModelConfig


class HuggingFaceAssetError(RuntimeError):
    """Raised when an HF asset is missing, unsafe, or semantically unsupported."""


@dataclass(frozen=True)
class HFModelMetadata:
    model_type: str
    architectures: tuple[str, ...]
    torch_dtype: str | None
    bos_token_id: int | None
    eos_token_ids: tuple[int, ...]
    pad_token_id: int | None
    model: ModelConfig


@dataclass(frozen=True)
class HFTokenizer:
    """Small stable surface over ``transformers.AutoTokenizer``."""

    backend: Any

    @property
    def bos_token_id(self) -> int | None:
        return self.backend.bos_token_id

    @property
    def eos_token_id(self) -> int | None:
        return self.backend.eos_token_id

    @property
    def pad_token_id(self) -> int | None:
        return self.backend.pad_token_id

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        result = self.backend.encode(
            text,
            add_special_tokens=add_special_tokens,
        )
        return [int(token_id) for token_id in result]

    def decode(
        self,
        token_ids: Sequence[int],
        *,
        skip_special_tokens: bool = False,
    ) -> str:
        return str(
            self.backend.decode(
                list(token_ids),
                skip_special_tokens=skip_special_tokens,
            )
        )

    def apply_chat_template(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        add_generation_prompt: bool = True,
    ) -> list[int]:
        result = self.backend.apply_chat_template(
            list(messages),
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
        )
        return [int(token_id) for token_id in result]


def _required_int(config: Mapping[str, Any], name: str) -> int:
    if name not in config:
        raise HuggingFaceAssetError(f"HF config is missing required field {name!r}")
    value = config[name]
    if type(value) is not int:
        raise HuggingFaceAssetError(f"HF config field {name!r} must be an int")
    return value


def _optional_token_id(config: Mapping[str, Any], name: str) -> int | None:
    value = config.get(name)
    if value is None:
        return None
    if type(value) is not int:
        raise HuggingFaceAssetError(f"HF config field {name!r} must be an int")
    return value


def _optional_bool(
    config: Mapping[str, Any],
    name: str,
    default: bool,
) -> bool:
    value = config.get(name, default)
    if type(value) is not bool:
        raise HuggingFaceAssetError(f"HF config field {name!r} must be a bool")
    return value


def _eos_token_ids(config: Mapping[str, Any]) -> tuple[int, ...]:
    value = config.get("eos_token_id")
    if value is None:
        return ()
    values = (value,) if type(value) is int else value
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise HuggingFaceAssetError("HF eos_token_id must be an int or sequence")
    normalized = tuple(values)
    if not normalized or any(type(item) is not int for item in normalized):
        raise HuggingFaceAssetError("HF eos_token_id must contain integers")
    return normalized


def adapt_hf_config(config: Mapping[str, Any]) -> HFModelMetadata:
    """Translate a supported HF ``config.json`` without guessing semantics."""

    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping")
    model_type = config.get("model_type")
    if model_type not in {"llama", "qwen2", "qwen3"}:
        raise HuggingFaceAssetError(
            "supported HF model_type values are 'llama', 'qwen2', and 'qwen3'; "
            f"got {model_type!r}"
        )
    hidden_act = config.get("hidden_act", "silu")
    if hidden_act not in {"silu", "swish"}:
        raise HuggingFaceAssetError(
            f"NanoInfer requires a SwiGLU-compatible activation, got {hidden_act!r}"
        )
    if config.get("use_sliding_window", False):
        raise HuggingFaceAssetError("sliding-window attention is not implemented")
    if config.get("rope_scaling") not in (None, {}):
        raise HuggingFaceAssetError("non-default rope_scaling is not implemented")

    architectures_value = config.get("architectures", ())
    if isinstance(architectures_value, str):
        architectures = (architectures_value,)
    elif isinstance(architectures_value, Sequence):
        architectures = tuple(str(value) for value in architectures_value)
    else:
        raise HuggingFaceAssetError("HF architectures must be a sequence")

    attention_dropout = config.get("attention_dropout", 0.0)
    if isinstance(attention_dropout, bool) or not isinstance(
        attention_dropout,
        (int, float),
    ):
        raise HuggingFaceAssetError("HF attention_dropout must be a real number")
    explicit_head_dim = config.get("head_dim")
    if explicit_head_dim is not None and type(explicit_head_dim) is not int:
        raise HuggingFaceAssetError("HF head_dim must be an int")

    # Qwen2's official implementation uses bias=True even though older exported
    # config.json files omit attention_bias. Qwen3 and Llama expose/use false.
    attention_bias = _optional_bool(
        config,
        "attention_bias",
        model_type == "qwen2",
    )
    num_attention_heads = _required_int(config, "num_attention_heads")
    num_key_value_heads = config.get(
        "num_key_value_heads",
        num_attention_heads,
    )
    if type(num_key_value_heads) is not int:
        raise HuggingFaceAssetError("HF num_key_value_heads must be an int")

    model = ModelConfig(
        vocab_size=_required_int(config, "vocab_size"),
        hidden_size=_required_int(config, "hidden_size"),
        intermediate_size=_required_int(config, "intermediate_size"),
        num_hidden_layers=_required_int(config, "num_hidden_layers"),
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        max_position_embeddings=_required_int(
            config,
            "max_position_embeddings",
        ),
        rope_theta=float(config.get("rope_theta", 10_000.0)),
        rms_norm_eps=float(config.get("rms_norm_eps", 1e-6)),
        tie_word_embeddings=_optional_bool(
            config,
            "tie_word_embeddings",
            False,
        ),
        dropout=float(attention_dropout),
        attention_head_dim=explicit_head_dim,
        attention_bias=attention_bias,
        qk_norm=model_type == "qwen3",
        rope_style="half",
    )
    try:
        model.validate_structure()
    except (TypeError, ValueError) as error:
        raise HuggingFaceAssetError(f"invalid HF model structure: {error}") from error

    torch_dtype = config.get("torch_dtype")
    if torch_dtype is not None and not isinstance(torch_dtype, str):
        raise HuggingFaceAssetError("HF torch_dtype must be a string")
    return HFModelMetadata(
        model_type=model_type,
        architectures=architectures,
        torch_dtype=torch_dtype,
        bos_token_id=_optional_token_id(config, "bos_token_id"),
        eos_token_ids=_eos_token_ids(config),
        pad_token_id=_optional_token_id(config, "pad_token_id"),
        model=model,
    )


def load_hf_config(path: str | Path) -> HFModelMetadata:
    source = Path(path)
    config_path = source / "config.json" if source.is_dir() else source
    if not config_path.is_file():
        raise HuggingFaceAssetError(f"HF config file does not exist: {config_path}")
    try:
        parsed = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise HuggingFaceAssetError(f"cannot read HF config: {error}") from error
    return adapt_hf_config(parsed)


def load_hf_tokenizer(
    model_path: str | Path,
    *,
    local_files_only: bool = True,
    trust_remote_code: bool = False,
) -> HFTokenizer:
    """Load a tokenizer while defaulting to local-only and no remote code."""

    try:
        from transformers import AutoTokenizer
    except ImportError as error:
        raise HuggingFaceAssetError(
            "tokenizer support requires the optional 'hf' dependencies"
        ) from error
    try:
        backend = AutoTokenizer.from_pretrained(
            str(model_path),
            local_files_only=local_files_only,
            trust_remote_code=trust_remote_code,
        )
    except Exception as error:
        raise HuggingFaceAssetError(f"cannot load HF tokenizer: {error}") from error
    return HFTokenizer(backend=backend)


def _safe_model_file(model_dir: Path, relative_name: str) -> Path:
    candidate_name = Path(relative_name)
    if candidate_name.is_absolute():
        raise HuggingFaceAssetError("safetensors index contains an absolute path")
    root = model_dir.resolve()
    candidate = (model_dir / candidate_name).resolve()
    if candidate != root and root not in candidate.parents:
        raise HuggingFaceAssetError("safetensors index escapes the model directory")
    if not candidate.is_file():
        raise HuggingFaceAssetError(f"safetensors shard does not exist: {candidate}")
    return candidate


def discover_safetensor_files(
    model_path: str | Path,
) -> tuple[tuple[Path, ...], tuple[str, ...] | None]:
    """Resolve a single file or HF sharded index with traversal protection."""

    source = Path(model_path)
    if source.is_file():
        if source.suffix != ".safetensors":
            raise HuggingFaceAssetError("weight file must use .safetensors")
        return (source.resolve(),), None
    if not source.is_dir():
        raise HuggingFaceAssetError(f"model path does not exist: {source}")
    single = source / "model.safetensors"
    if single.is_file():
        return (single.resolve(),), None
    index_path = source / "model.safetensors.index.json"
    if not index_path.is_file():
        raise HuggingFaceAssetError(
            "expected model.safetensors or model.safetensors.index.json"
        )
    try:
        index = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise HuggingFaceAssetError(f"cannot read safetensors index: {error}") from error
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, Mapping) or not weight_map:
        raise HuggingFaceAssetError("safetensors index requires a non-empty weight_map")
    if any(not isinstance(name, str) for name in weight_map):
        raise HuggingFaceAssetError("safetensors tensor names must be strings")
    shard_values = tuple(weight_map.values())
    if any(not isinstance(name, str) or not name for name in shard_values):
        raise HuggingFaceAssetError("safetensors shard names must be strings")
    shard_names = set(shard_values)
    files = tuple(_safe_model_file(source, name) for name in sorted(shard_names))
    return files, tuple(sorted(weight_map))


def load_safetensors_state_dict(
    model_path: str | Path,
    *,
    device: str = "cpu",
) -> dict[str, torch.Tensor]:
    """Load every declared shard and reject duplicate or mismatched indexes."""

    try:
        from safetensors.torch import load_file
    except ImportError as error:
        raise HuggingFaceAssetError(
            "safetensors support requires the optional 'hf' dependencies"
        ) from error
    files, expected_names = discover_safetensor_files(model_path)
    state: dict[str, torch.Tensor] = {}
    for shard in files:
        loaded = load_file(str(shard), device=device)
        duplicates = sorted(set(state) & set(loaded))
        if duplicates:
            raise HuggingFaceAssetError(
                f"duplicate tensors across safetensors shards: {duplicates}"
            )
        state.update(loaded)
    if expected_names is not None and set(state) != set(expected_names):
        missing = sorted(set(expected_names) - set(state))
        unexpected = sorted(set(state) - set(expected_names))
        raise HuggingFaceAssetError(
            f"safetensors index mismatch: missing={missing}, unexpected={unexpected}"
        )
    return state
