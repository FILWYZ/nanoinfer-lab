"""NanoInfer reference runtime."""

from .comparison import ComparisonReport, compare_tensors
from .baseline import BaselineResult, CachedBaselineResult
from .cache import CacheSnapshot, KVCacheStorage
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
    greedy_generate,
)
from .model import NanoInferModel
from .weights import (
    LoadReport,
    WeightLoadError,
    adapt_minimind_state_dict,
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
    "KVCacheStorage",
    "LoadReport",
    "ModelConfig",
    "NanoInferConfig",
    "NanoInferModel",
    "ReferenceExecutor",
    "RuntimeConfig",
    "UnsupportedConfigurationError",
    "WeightLoadError",
    "adapt_minimind_state_dict",
    "compare_tensors",
    "load_minimind_weights_strict",
    "greedy_generate",
]
