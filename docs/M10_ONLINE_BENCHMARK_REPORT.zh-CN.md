# NanoInfer M10：Online Serving Benchmark 报告

更新日期：2026-08-08  
状态：**工程与 RTX 5060 实测已通过；统一教学待主体优化完成后进行**

## 1. 为什么现在升级 Benchmark

单请求 Cached Decode 能证明 KV Cache 和 CUDA Kernel 有效，但不能回答在线服务的核心问题：

- 到达率增加时，系统从哪里开始排队；
- Dynamic Batch 是否真正提高 Request/Token Throughput；
- TTFT、TPOT、E2E 的 P95/P99 是否在饱和点恶化；
- NanoInfer 相比串行 Transformers 有多少收益；
- 与成熟 Continuous Batching 引擎 vLLM 还有多大差距；
- 下一项优化应由哪个实际瓶颈驱动。

M10 因此不改模型数学，而是建立可复现的 open-loop 测量合同，并用测量结果决定后续优化。

## 2. 公平测量合同

### 2.1 为什么使用 Open-loop

Closed-loop 客户端必须等上一个请求完成后才发送下一个请求，后端越慢，实际发送得越少，会
掩盖排队和过载。M10 使用 deterministic open-loop：

```text
scheduled arrival = start + request_index / request_rate
```

请求任务按计划时间独立创建，不等待之前请求完成。报告同时记录 scheduled/actual arrival lag，
确保 Python event loop 没有把目标到达率静默改小。

### 2.2 固定 Workload

```text
Model: Qwen2.5-0.5B
Device: NVIDIA GeForce RTX 5060, 7.96 GiB
DType: BF16
Prompts: 4 个固定中文 AI Infra 问题
Output: 16 tokens/request
Sampling: greedy, fixed length, EOS disabled
Request rates: 1 / 5 / 10 / 20 req/s
Measured: 20 requests/rate
Warm-up: 4 requests/rate，不进入统计
Arrival: deterministic open-loop
```

合并报告生成器会检查所有后端的 prompt token IDs、rate、请求数、warm-up、输出长度和
sampling 字符串完全相同；合同不一致直接失败。

### 2.3 两组可比较口径

1. **In-process Runtime**：NanoInfer vs Transformers eager serial；排除 HTTP；
2. **OpenAI Serving**：NanoInfer uvicorn vs vLLM OpenAI server；使用同一个 httpx/SSE 客户端。

不把 in-process NanoInfer 与 HTTP vLLM 直接计算比值。外部 OpenAI API 无法取得逐请求内部
Queue latency，因此该字段明确为 `n/a`，TTFT/E2E 已包含 HTTP 与服务内部排队。

## 3. 实现内容

新增 `online_benchmark.py`：

- `OnlineBackend` 协议；
- `BackendGeneration` 与逐请求 `RequestTrace`；
- scheduled/arrival/first-token/token/terminal 时间线；
- 线性插值 P50/P95/P99；
- achieved arrival rate、request throughput、token throughput、failure rate；
- 失败请求保留而不是中止整轮测试。

`run_online_benchmark.py` 提供：

- NanoInfer direct Manager Adapter；
- Transformers eager serial Adapter；
- 通用 OpenAI SSE Adapter，可测 NanoInfer/vLLM；
- 每个 rate 独立 warm-up、JSON 与 Markdown 输出；
- NanoInfer 每档 Batch/Prefill/Decode/Graph 诊断快照。

`generate_online_benchmark_report.py` 校验合同并生成机器可审计的合并 JSON/Markdown。

## 4. In-process：NanoInfer vs Transformers

### 4.1 绝对结果

| Rate | NanoInfer req/s | NanoInfer tok/s | Transformers req/s | Transformers tok/s |
|---:|---:|---:|---:|---:|
| 1 | 1.04 | 16.70 | 1.04 | 16.65 |
| 5 | 5.11 | 81.72 | 4.98 | 79.74 |
| 10 | 9.02 | 144.25 | 5.19 | 82.97 |
| 20 | 9.36 | 149.71 | 5.19 | 82.99 |

20 req/s 时，NanoInfer Token Throughput 是 Transformers serial 的约 `1.80×`（第一次
正式运行为 `2.17×`；带诊断复跑的 `1.80×` 作为保守最终值）。Transformers 的容量约
5.19 req/s，10/20 req/s 的 Queue P95 达 1.68/2.58 秒；NanoInfer 通过 Continuous
Batching 提高容量，但并未线性扩展到 20 req/s。

### 4.2 延迟解释

低负载下 Transformers TTFT 更短，但 TPOT 较慢；高负载下串行 Queue 使 TTFT 快速恶化。
NanoInfer 在 20 req/s 的 TTFT P95 为 500.58 ms，仍显著低于 Transformers 的
2,590.58 ms，但 TPOT P95 上升到 154.09 ms，表明 NanoInfer 自身也已经饱和。

## 5. 同 HTTP/SSE：NanoInfer vs vLLM

### 5.1 环境处理

按 [vLLM 官方 GPU 安装说明](https://docs.vllm.ai/en/v0.13.0/getting_started/installation/gpu/)
创建独立 `.venv-vllm`，避免破坏 NanoInfer 环境。记录版本：

```text
vLLM: 0.26.1rc1.dev517+g58d3918e3 (cu130 nightly)
Torch: 2.13.0+cu130
CUDA capability: sm120
VLLM_USE_FLASHINFER_SAMPLER=0
VLLM_USE_V2_MODEL_RUNNER=0
```

默认 V2 runner 在当前 WSL 报 `UVA is not available`；切到保留的 V1 runner 后，Qwen
权重、FlashAttention、torch.compile、Paged KV 与 CUDA Graph 均正常启动。该兼容处理
和版本属于 Artifact 的实验环境，不外推到其他 vLLM/OS/GPU 组合。

### 5.2 绝对结果

| Rate | NanoInfer tok/s | vLLM tok/s | NanoInfer TTFT P95 | vLLM TTFT P95 | NanoInfer TPOT P95 | vLLM TPOT P95 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16.71 | 16.79 | 37.10 ms | 11.24 ms | 9.14 ms | 6.14 ms |
| 5 | 81.62 | 82.86 | 33.63 ms | 9.73 ms | 6.60 ms | 3.75 ms |
| 10 | 141.90 | 163.21 | 69.07 ms | 8.90 ms | 47.23 ms | 3.75 ms |
| 20 | 146.31 | 316.03 | 544.52 ms | 13.32 ms | 157.25 ms | 3.84 ms |

20 req/s 时：

- NanoInfer 完成 20/20、0 失败；
- vLLM 完成 20/20、0 失败；
- NanoInfer 9.14 req/s / 146.31 tok/s；
- vLLM 19.75 req/s / 316.03 tok/s；
- NanoInfer throughput 为 vLLM 的 `0.46×`，即 vLLM 约 `2.16×`；
- NanoInfer TTFT/TPOT/E2E P95 分别是 vLLM 的 40.89×/40.93×/23.92×。

项目因此可以诚实表述为“实现了主体架构并超过串行 Transformers”，不能表述为“达到或
超过 vLLM”。

## 6. Profile 归因：为什么 10 req/s 后 TPOT 恶化

M9 phase timing 与 M10 每档独立 diagnostics 给出：

| Rate | Iterations | Mean processed/iter | Decode groups | Decode groups/iter | Decode group P95 | Graph fallback |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 320 | 1.00 | 300 | 0.94 | 8.54 ms | 0 |
| 5 | 320 | 1.00 | 300 | 0.94 | 5.93 ms | 0 |
| 10 | 123 | 2.60 | 300 | 2.44 | 5.89 ms | 0 |
| 20 | 43 | 7.44 | 244 | 5.67 | 6.03 ms | 0 |

单个 Decode Group 没有随负载显著变慢，CUDA Graph 也没有 fallback；问题是当前
`ContinuousBatchEngine` 按 **精确 logical KV length** 分组：新请求持续进入后，不同长度
请求在同一 iteration 被拆为多个 group 串行执行。

20 req/s 每轮平均执行 5.67 个 Decode Group。每组约 6 ms，即使单组很快，一轮 wall time
仍被多组相加；请求只能等下一轮，TPOT 随之放大。vLLM 的 ragged Paged Attention 能让不同
sequence length 在同一批次执行，因此在高负载仍保持约 3.8 ms TPOT。

这个证据排除了以下错误优先级：

- 不是先继续增加 CUDA Graph Bucket：fallback 已为 0；
- 不是先优化 Prefill：20 req/s Prefill P95 约 23.76 ms，主要恶化来自 Decode 多组串行；
- 不是先做 INT4：量化会降低单组计算，但不会消除 5.67 组/iteration 的调度碎片；
- Prefix Cache 对四个轮换短 prompt 有潜在收益，但不能解决不同 Decode length 合批。

## 7. 验证结果

```text
NanoInfer direct:       80/80 requests, 0 failed
Transformers serial:    80/80 requests, 0 failed
NanoInfer OpenAI/SSE:   80/80 requests, 0 failed
vLLM OpenAI/SSE:        80/80 requests, 0 failed
M10 unit tests:         4 passed
Ruff（M10 变更范围）:   passed
普通全量回归：          150 passed, 1 deselected, 13 subtests
CUDA blocking 回归：    150 passed, 1 deselected, 13 subtests
```

所有原始 trace 均保留在 JSON；合并报告不是手抄表格，可由脚本重建。

## 8. 当前限制

- 每档只有 20 请求，P99 是工程趋势而不是生产 SLA；后续可扩展 100+ 请求长稳压测；
- 到达模式为 deterministic，不是 Poisson；便于复现但不模拟 burst；
- Transformers baseline 是串行 eager server core，不是 TGI；
- vLLM 启用了其默认 Prefix Cache、Chunked Prefill、FlashAttention、torch.compile 和 CUDA
  Graph；这是成熟引擎现实对照，不是单变量 Attention microbenchmark；
- NanoInfer/vLLM 外部 API 无 per-request Queue 字段，因此 HTTP 表不报告 Queue latency；
- vLLM 使用 nightly 与 WSL V1 runner workaround，结果只适用于记录环境。

## 9. 下一步

先完成 M11 Docker/Compose/CI，把服务、Prometheus 和 Grafana 的复现入口固化。随后 M12 的
第一优先级由本次 Profile 决定为：

1. 扩展 Paged KV external transaction，支持每 row 独立 `expected_start`；
2. CUDA Graph Dispatcher 接受 ragged `position_ids`；
3. Continuous Engine 按 Context Bucket 合并不同 logical length，而非精确 length；
4. 用 visible mask 保证每 row 只读自己的有效 prefix；
5. A/B 验证 decode groups/iteration、TPOT、throughput 和数值一致性；
6. 再由新 Profile 决定 Prefix Cache、Chunked Prefill、INT8/INT4 或 Sampling Fusion。
