"""NanoInfer reference runtime."""

from .baseline import BaselineResult, CachedBaselineResult
from .cache import CacheSnapshot, KVCacheBackend, KVCacheMetrics, KVCacheStorage
from .comparison import ComparisonReport, compare_tensors
from .config import (
    ModelConfig,
    NanoInferConfig,
    RuntimeConfig,
    UnsupportedConfigurationError,
)
from .continuous_batching import (
    ContinuousBatchEngine,
    EngineRequestState,
    EngineSnapshot,
    ExecutionGroup,
    IterationResult,
)
from .cuda_graph import (
    CUDAGraphDecodeDispatcher,
    CUDAGraphMetrics,
    GraphBucket,
    StaticPagedDecodeCore,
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
from .scheduler import (
    AdmissionBlockReason,
    FCFSScheduler,
    Request,
    RequestStatus,
    SchedulerConfig,
    SchedulerDecision,
    SchedulerSnapshot,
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
    "AdmissionBlockReason",
    "BaselineResult",
    "BlockAllocator",
    "BlockTable",
    "CUDAGraphDecodeDispatcher",
    "CUDAGraphMetrics",
    "CacheSnapshot",
    "CachedBaselineResult",
    "CachedForwardOutput",
    "ComparisonReport",
    "ContinuousBatchEngine",
    "EngineRequestState",
    "EngineSnapshot",
    "ExecutionGroup",
    "FCFSScheduler",
    "FinishReason",
    "GenerationConfig",
    "GenerationResult",
    "GraphBucket",
    "HFModelMetadata",
    "HFTokenizer",
    "HuggingFaceAssetError",
    "IterationResult",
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
    "Request",
    "RequestKVState",
    "RequestStatus",
    "RuntimeConfig",
    "SchedulerConfig",
    "SchedulerDecision",
    "SchedulerSnapshot",
    "StaticPagedDecodeCore",
    "UnsupportedConfigurationError",
    "WeightLoadError",
    "adapt_hf_config",
    "adapt_hf_state_dict",
    "adapt_minimind_state_dict",
    "compare_tensors",
    "discover_safetensor_files",
    "generate",
    "greedy_generate",
    "load_hf_config",
    "load_hf_tokenizer",
    "load_hf_weights_strict",
    "load_minimind_weights_strict",
    "load_safetensors_state_dict",
    "sample_next_tokens",
]
