# NanoInfer 当前状态

更新日期：2026-08-08

## 工程进度

| 里程碑 | 状态 | 核心证据 |
|---|---|---|
| M0 基线 Runtime/CUDA | 已通过 | Fixed KV、Cached Decode、4 类融合算子、RTX 5060 性能报告 |
| M1 HF/Qwen 接入 | 已通过 | Qwen2.5-0.5B / Qwen3-0.6B Transformers Oracle |
| M2 GQA/BF16/Sampling | 已通过 | MHA/GQA/MQA、Q/K Norm、BF16 和 Sampling 测试 |
| M3 Paged KV Cache | 工程已通过；待教学验收 | Fixed/Paged 对齐、Block 生命周期、OOM 回滚、容量/延迟 Artifact |
| M4 Request Scheduler | 工程已通过；统一教学待后续 | FCFS、三重 Admission、终态释放与 RTX 5060 Artifact |
| M5 Continuous Batching | Grouped 版本工程已通过；统一教学待后续 | 动态加入退出、混合 Phase、吞吐 A/B |
| M6 CUDA Graph | 工程已通过；统一教学待后续 | Batch×Context Bucket、事务 Paged KV、Dispatcher、Continuous Engine 接入与 RTX 5060 A/B |
| M7 OpenAI Serving | 工程已通过；统一教学待后续 | Async Request Manager、ModelRunner、OpenAI completions/chat/models、SSE、health/metrics、真实 Qwen uvicorn |
| M8 生产级请求管理 | 实现与五类故障矩阵通过；一项门禁待复跑 | Cancellation、Timeout、Queue Limit、Backpressure、故障/优雅退出资源回收已通过；SSE client-disconnect cleanup 待授权复跑 |
| M9 Observability | 工程已通过；统一教学待后续 | Request timeline、Prometheus Histogram/Counter/Gauge、Grafana 9 面板、真实 Qwen RTX 5060 Artifact |
| M10 Online Benchmark | 工程已通过；统一教学待后续 | 1/5/10/20 req/s open-loop、NanoInfer/Transformers/vLLM、公平合同与自动报告 |

## M3 最终结果

Paged KV 已实现 `KVBlockPool → BlockAllocator → BlockTable → RequestKVState`，支持
Request 级 allocate、append、free、reuse、跨块读写和事务式 abort。

RTX 5060、FP16、4 层/Hkv2/D32、`max_batch=8`、`max_sequence=256`、8 个请求各 32
token 的实测：

- Fixed/Paged Prefill + Decode logits 最大绝对误差：`0.0`；
- 物理 KV Pool：`2.0 MiB → 0.5 MiB`，减少 `75%`；
- Pool utilization：`12.5% → 50.0%`；
- Reservation efficiency：`12.5% → 100%`；
- v1 逐 token 写入改为 v2 Block chunk 后，Paged TTFT P50：
  `9.026 ms → 3.384 ms`，降低约 `62.5%`；
- 最终 Paged 相对 Fixed：TTFT 慢 `16.3%`，TPOT 慢 `8.2%`；该开销来自连续 KV
  materialization，未虚标为延迟优化；
- OOM 回滚、模型中间层异常回滚、Block/request id 释放复用全部通过；
- 普通和 `CUDA_LAUNCH_BLOCKING=1`：均为 `106 passed, 13 subtests passed`；
- Ruff 静态检查通过。

## M4 最终结果

- Request 六状态、Waiting/Running Queue 和严格 FCFS 已实现；
- Batch、Token、KV 三重预算均在模型执行前生效；
- Paged KV 使用 `ceil((prompt + max_new) / block_size) × block_size` 最坏长度预留；
- 200 轮、每轮 8 请求：Schedule P50 `7.618 μs`、P95 `11.086 μs`；
- 故障请求转为 FAILED 后 reserved KV、allocated blocks、used tokens 全部归零；
- 普通和 `CUDA_LAUNCH_BLOCKING=1` 均为 `117 passed, 13 subtests passed`。

## 工程状态与学习状态

M3/M4/M5/M6/M7/M9/M10 的代码、测试、服务器实测与技术文档已经完成；M8 代码和五类故障矩阵
已通过，但 SSE client-disconnect 门禁仍待授权复跑。按当前约定先连续推进主体优化，
个人掌握状态均未检测，因此只标记“工程已通过”，不标记“已掌握”。

## M5 最终结果

- Uniform 8×P16/O8：E2E `189.38 → 39.77 ms`，Token throughput
  `337.95 → 1609.09 tok/s`，提升 `4.76×`；
- Mixed 8 requests：E2E `133.46 → 100.97 ms`，Token throughput
  `337.18 → 445.66 tok/s`，提升 `1.32×`；
- Continuous 与 Sequential 输出 token 完全一致；
- 完成后 64/64 Block 空闲；
- 普通和阻塞回归均为 `124 passed, 13 subtests passed`。

## M6 最终结果

- B1/B2/B4/B8/B16 × Context Bucket CUDA Graph Dispatcher 已实现；
- B1/B3 padding 下 Reference vs Graph max abs `0.0009765625`，Static vs Graph 为 `0`；
- B1/B2/B4/B8/B16 TPOT 相对动态 Eager 提升分别为
  `6.12×/6.95×/7.93×/8.87×/10.89×`；
- Mixed Continuous Batching E2E `120.00 → 40.77 ms`，提升 `2.94×`，输出完全一致；
- 捕获时间、额外显存、replay/fallback/capture failure 均进入指标；
- 普通和阻塞回归均为 `129 passed`。

## 下一步

下一工程阶段为 M11 部署工程；同时保留 M8 SSE 断连复跑门禁：

1. Dockerfile 与 CPU/CUDA 目标；
2. Compose 一键启动 NanoInfer、Prometheus、Grafana；
3. Unit/Format/Static/CPU/CUDA 条件 CI；
4. 配置文件和启动参数管理；
5. 用户授权后复跑 SSE client-disconnect cleanup；
6. M12 优先实现 Profile 证明必要的 Ragged Paged Decode。

## 证据入口

- `docs/M3_PAGED_KV_OPTIMIZATION_REPORT.zh-CN.md`
- `docs/M4_REQUEST_SCHEDULER_OPTIMIZATION_REPORT.zh-CN.md`
- `artifacts/m3_paged_kv/paged_kv_rtx5060_fp16.json`
- `artifacts/m3_paged_kv/paged_kv_rtx5060_fp16_v2.json`
- `tests/test_paged_cache.py`
- `scripts/run_paged_kv_validation.py`
- `artifacts/m4_scheduler/scheduler_rtx5060_fp16_v1.json`
- `tests/test_scheduler.py`
- `scripts/run_scheduler_validation.py`
- `docs/M5_CONTINUOUS_BATCHING_OPTIMIZATION_REPORT.zh-CN.md`
- `artifacts/m5_continuous_batching/continuous_batching_rtx5060_fp16_v1.json`
- `tests/test_continuous_batching.py`
- `scripts/run_continuous_batching_validation.py`
- `docs/M6_CUDA_GRAPH_DESIGN_AUDIT.zh-CN.md`
- `docs/M6_CUDA_GRAPH_OPTIMIZATION_REPORT.zh-CN.md`
- `artifacts/m6_cuda_graph/cuda_graph_rtx5060_fp16_v4.json`
- `tests/test_cuda_graph.py`
- `scripts/run_cuda_graph_validation.py`
- `docs/M7_OPENAI_SERVING_OPTIMIZATION_REPORT.zh-CN.md`
- `artifacts/m7_serving/qwen25_openai_serving_rtx5060_v1.json`
- `src/nanoinfer/serving.py`
- `src/nanoinfer/api.py`
- `src/nanoinfer/server.py`
- `tests/test_serving.py`
- `docs/M8_REQUEST_GOVERNANCE_OPTIMIZATION_REPORT.zh-CN.md`
- `artifacts/m8_request_governance/request_governance_rtx5060_v1.json`
- `docs/M9_OBSERVABILITY_OPTIMIZATION_REPORT.zh-CN.md`
- `artifacts/m9_observability/qwen25_observability_rtx5060_v1.json`
- `src/nanoinfer/observability.py`
- `tests/test_observability.py`
- `scripts/run_observability_validation.py`
- `deploy/prometheus/prometheus.yml`
- `deploy/grafana/dashboards/nanoinfer-overview.json`
- `docs/M10_ONLINE_BENCHMARK_REPORT.zh-CN.md`
- `artifacts/m10_online_benchmark/ONLINE_BENCHMARK_REPORT.md`
- `artifacts/m10_online_benchmark/comparison_qwen25_rtx5060_v2.json`
- `artifacts/m10_online_benchmark/nanoinfer_qwen25_rtx5060_v2_diagnostics.json`
- `src/nanoinfer/online_benchmark.py`
- `tests/test_online_benchmark.py`
- `scripts/run_online_benchmark.py`
- `scripts/generate_online_benchmark_report.py`
- `docs/ROADMAP.md`
- `docs/LEARNING_PLAN.md`
