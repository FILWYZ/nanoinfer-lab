# Public Performance Evidence

This directory contains the compact evidence needed to audit NanoInfer's public performance claims.
Large PyTorch Profiler traces are excluded from Git because they exceed 10 MB and can be regenerated
with the commands in [VALIDATION.md](../docs/VALIDATION.md).

## Evidence map

| Path | Purpose |
|---|---|
| `day06_performance_baseline/b1_p128_o32_fp16_sdpa_baseline_v1.json` | Initial Cached and Full-Prefix raw samples |
| `day06_performance_baseline/cached_decode_profile_summary.json` | Initial Decode hotspot summary |
| `day06_performance_baseline/rope_kv_append_microbenchmark_v1.json` | Fused RoPE+KV append microbenchmark |
| `day07_rmsnorm/b1_p128_o32_deferred_residual_on_v1_repeat20.json` | Final repeated end-to-end main workload |
| `day07_rmsnorm/optimization_summary.json` | Initial-to-final metrics and validation summary |
| `day07_rmsnorm/deferred_residual_v1_profile_summary.json` | Final Decode hotspot summary |
| `day07_rmsnorm/*_microbenchmark_v1.json` | Fused operator microbenchmarks |
| `day07_final_shape_sweep/shape_sweep_summary.json` | Six B/P Cached vs Full-Prefix cases |
| `hf_qwen25_validation.json` | Qwen2.5-0.5B BF16 Transformers Oracle |
| `hf_qwen25_validation_fp32.json` | Qwen2.5-0.5B FP32 correctness Oracle |
| `hf_qwen3_validation.json` | Qwen3-0.6B BF16 Transformers Oracle |
| `hf_qwen3_validation_fp32.json` | Qwen3-0.6B FP32 correctness Oracle |
| `m3_paged_kv/paged_kv_rtx5060_fp16.json` | Paged KV v1：逐 token 写入的正确性、容量与延迟基线 |
| `m3_paged_kv/paged_kv_rtx5060_fp16_v2.json` | Paged KV v2：Block chunk 写入后的最终 RTX 5060 结果 |
| `m4_scheduler/scheduler_rtx5060_fp16_v1.json` | FCFS、Token/KV Admission、故障释放和调度开销证据 |
| `m5_continuous_batching/continuous_batching_rtx5060_fp16_v1.json` | Uniform/Mixed Sequential vs Continuous 公平 A/B |
| `m6_cuda_graph/cuda_graph_rtx5060_fp16_v4.json` | B1/B2/B4/B8/B16 Eager/Static/Graph、显存、正确性与 Mixed E2E |
| `m7_serving/qwen25_openai_serving_rtx5060_v1.json` | 真实 Qwen2.5 BF16 OpenAI API、Chat、SSE、KV/Graph Metrics |
| `m8_request_governance/request_governance_rtx5060_v1.json` | Cancellation/Timeout/Backpressure/Failure/Shutdown 资源不变量 |
| `m9_observability/qwen25_observability_rtx5060_v1.json` | Qwen2.5 BF16 请求时间线、Prometheus 指标面、Grafana Dashboard 与资源终态 |
| `m10_online_benchmark/comparison_qwen25_rtx5060_v2.json` | 同合同 NanoInfer/Transformers/vLLM 四档 open-loop 合并对比 |
| `m10_online_benchmark/nanoinfer_qwen25_rtx5060_v2_diagnostics.json` | NanoInfer 每档 Batch/Prefill/Decode/Graph 饱和诊断 |
| `m11_deployment/deployment_rtx5060_wsl_v1.json` | RTX 5060 WSL 部署静态契约、GPU 环境与 Docker live gate 状态 |
| `m12_ragged_decode/exact_qwen25_rtx5060_v2.json` | 旧 exact-length Decode grouping 的反转顺序复测基线 |
| `m12_ragged_decode/ragged_qwen25_rtx5060_v2.json` | Ragged context-bucket grouping 的 RTX 5060 保留证据 |
| `m12_adaptive_decode/adaptive_qwen25_rtx5060_v1.json` | 跨 context bucket 自适应合并的负结果证据（未设为默认） |
| `m12_prefill_last/prefill_projection_qwen25_rtx5060_v2.json` | P64/P128 仅末 token logits 的延迟、显存和正确性 A/B |
| `m12_graph_argmax/{logits,argmax}_qwen25_rtx5060_v1.json` | Graph 内收 Argmax 的负结果在线 A/B |
| `m12_chunked_prefill/{one_shot,chunk32}_qwen25_rtx5060_v1.json` | P40-P64 Chunked Prefill 的负结果在线 A/B |
| `m12_prefix_cache/{off,on}_qwen25_rtx5060_v2.json` | 4 个重复 prompt 的 Exact Prefix KV Cache 反转顺序 A/B |
| `final_release/final_repeated_qwen25_rtx5060_v2.json` | 最终默认策略在 1/5/10/20 req/s 的 Qwen2.5 BF16 四档报告 |
| `final_release/unique_cache_{off,on}_qwen25_rtx5060_v3.json` | one-hit filter 在 40 个唯一 prompt 下的零污染门禁 |

Asset hashes, environment and interpretation for the four real-model reports are
documented in [HF_QWEN_VALIDATION.md](../docs/HF_QWEN_VALIDATION.md).
Paged KV 的指标定义、v1/v2 A/B 与限制见
[M3_PAGED_KV_OPTIMIZATION_REPORT.zh-CN.md](../docs/M3_PAGED_KV_OPTIMIZATION_REPORT.zh-CN.md)。
Scheduler 指标与限制见
[M4_REQUEST_SCHEDULER_OPTIMIZATION_REPORT.zh-CN.md](../docs/M4_REQUEST_SCHEDULER_OPTIMIZATION_REPORT.zh-CN.md)。
Continuous Batching 的吞吐证据与边界见
[M5_CONTINUOUS_BATCHING_OPTIMIZATION_REPORT.zh-CN.md](../docs/M5_CONTINUOUS_BATCHING_OPTIMIZATION_REPORT.zh-CN.md)。
CUDA Graph 与 OpenAI Serving 的证据和边界分别见
[M6_CUDA_GRAPH_OPTIMIZATION_REPORT.zh-CN.md](../docs/M6_CUDA_GRAPH_OPTIMIZATION_REPORT.zh-CN.md)
和 [M7_OPENAI_SERVING_OPTIMIZATION_REPORT.zh-CN.md](../docs/M7_OPENAI_SERVING_OPTIMIZATION_REPORT.zh-CN.md)。
请求治理与可观测性分别见
[M8_REQUEST_GOVERNANCE_OPTIMIZATION_REPORT.zh-CN.md](../docs/M8_REQUEST_GOVERNANCE_OPTIMIZATION_REPORT.zh-CN.md)
和 [M9_OBSERVABILITY_OPTIMIZATION_REPORT.zh-CN.md](../docs/M9_OBSERVABILITY_OPTIMIZATION_REPORT.zh-CN.md)。
在线压测合同、四后端结果和 Profile 归因见
[M10_ONLINE_BENCHMARK_REPORT.zh-CN.md](../docs/M10_ONLINE_BENCHMARK_REPORT.zh-CN.md)。
部署拓扑、安全边界和当前 live gate 见
[M11_DEPLOYMENT_ENGINEERING_REPORT.zh-CN.md](../docs/M11_DEPLOYMENT_ENGINEERING_REPORT.zh-CN.md)。
Ragged Decode 的事务设计、两轮 A/B 与边界见
[M12_RAGGED_PAGED_DECODE_OPTIMIZATION_REPORT.zh-CN.md](../docs/M12_RAGGED_PAGED_DECODE_OPTIMIZATION_REPORT.zh-CN.md)。
被拒绝的跨 bucket 合并实验见
[M12_ADAPTIVE_CONTEXT_MERGE_EXPERIMENT.zh-CN.md](../docs/M12_ADAPTIVE_CONTEXT_MERGE_EXPERIMENT.zh-CN.md)。
Prefill 末 token 投影的显存收益与性能边界见
[M12_PREFILL_LAST_LOGITS_OPTIMIZATION_REPORT.zh-CN.md](../docs/M12_PREFILL_LAST_LOGITS_OPTIMIZATION_REPORT.zh-CN.md)。
Graph 内 Argmax 未形成真实 fusion 的负结果见
[M12_GRAPH_ARGMAX_EXPERIMENT.zh-CN.md](../docs/M12_GRAPH_ARGMAX_EXPERIMENT.zh-CN.md)。
Chunked Prefill 在当前短上下文合同下被关闭的依据见
[M12_CHUNKED_PREFILL_EXPERIMENT.zh-CN.md](../docs/M12_CHUNKED_PREFILL_EXPERIMENT.zh-CN.md)。
Prefix Cache 的 block ownership、tail 隔离与在线收益见
[M12_PREFIX_CACHE_OPTIMIZATION_REPORT.zh-CN.md](../docs/M12_PREFIX_CACHE_OPTIMIZATION_REPORT.zh-CN.md)。

## Interpretation rules

- End-to-end TPOT and throughput determine whether an optimization is retained.
- Microbenchmarks explain local kernel behavior; they do not replace runtime results.
- Results apply to the recorded GPU, toolchain, model shape and workload.
- Synthetic token IDs exclude tokenizer, networking, queuing and scheduler time.
- The repository does not claim equivalence to production engines such as vLLM or TensorRT-LLM.
