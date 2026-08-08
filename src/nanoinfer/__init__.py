"""NanoInfer reference runtime."""

from .comparison import ComparisonReport, compare_tensors
from .baseline import BaselineResult, CachedBaselineResult
from .cache import CacheSnapshot, KVCacheBackend, KVCacheMetrics, KVCacheStorage
from .config import (
    ModelConfig,
    NanoInferConfig,
    RuntimeConfig,
    UnsupportedConfigurationError,
)
from .executor import CachedForwardOutput, ReferenceExecutor
from .generation import (
    FinishReason,
    GenerationConfig,
    GenerationResult,
    generate,
    greedy_generate,
    sample_next_tokens,
)
from .huggingface import (
    HFModelMetadata,
    HFTokenizer,
    HuggingFaceAssetError,
    adapt_hf_config,
    discover_safetensor_files,
    load_hf_config,
    load_hf_tokenizer,
    load_safetensors_state_dict,
)
from .model import NanoInferModel
from .paged_cache import (
    BlockAllocator,
    BlockTable,
    KVBlockPool,
    PagedKVCacheStorage,
    RequestKVState,
)
from .weights import (
    LoadReport,
    WeightLoadError,
    adapt_hf_state_dict,
    adapt_minimind_state_dict,
    load_hf_weights_strict,
    load_minimind_weights_strict,
)

__all__ = [
    "ComparisonReport",
    "BaselineResult",
    "CachedBaselineResult",
    "CacheSnapshot",
    "CachedForwardOutput",
    "FinishReason",
    "GenerationConfig",
    "GenerationResult",
    "HFModelMetadata",
    "HFTokenizer",
    "HuggingFaceAssetError",
    "BlockAllocator",
    "BlockTable",
    "KVBlockPool",
    "KVCacheBackend",
    "KVCacheMetrics",
    "KVCacheStorage",
    "LoadReport",
    "ModelConfig",
    "NanoInferConfig",
    "NanoInferModel",
    "PagedKVCacheStorage",
    "ReferenceExecutor",
    "RuntimeConfig",
    "RequestKVState",
    "UnsupportedConfigurationError",
    "WeightLoadError",
    "adapt_hf_config",
    "adapt_hf_state_dict",
    "adapt_minimind_state_dict",
    "compare_tensors",
    "discover_safetensor_files",
    "load_hf_config",
    "load_hf_tokenizer",
    "load_hf_weights_strict",
    "load_minimind_weights_strict",
    "load_safetensors_state_dict",
    "generate",
    "greedy_generate",
    "sample_next_tokens",
]
