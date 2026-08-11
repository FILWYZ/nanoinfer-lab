# NanoInfer Lab

[![CI](https://github.com/FILWYZ/nanoinfer-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/FILWYZ/nanoinfer-lab/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](./pyproject.toml)
[![License](https://img.shields.io/badge/license-MIT-green)](./LICENSE)

一个面向学习与工程验证的单 GPU LLM 推理 Runtime。

> A learning-oriented single-GPU LLM inference runtime built with PyTorch and
> CUDA, with reproducible RTX 5060 experiments.

NanoInfer Lab 从一个可审计的 PyTorch Decoder-only Reference Model 出发，逐步实现真实
HF/Qwen 权重加载、增量推理、Paged KV Cache、请求调度、Continuous Batching、CUDA Graph、
OpenAI-compatible Serving、请求治理、指标和在线 Benchmark。

这是个人学习项目，不是 vLLM/TensorRT-LLM 的替代品，也不宣称具备通用生产性能。项目重点是
记录一条完整且可复核的推理系统学习路线：为什么选择某项优化、如何验证正确性、结果是否值得
保留，以及哪些实验因为负收益被关闭。

## 项目范围

当前验证合同：

```text
GPU: NVIDIA GeForce RTX 5060
Models: Qwen2.5-0.5B / Qwen3-0.6B
DType: BF16 / FP16
Runtime: single process, single worker, single GPU
Maximum context in final serving benchmark: 128 tokens
```

## 架构

```mermaid
flowchart TD
    A["OpenAI HTTP / SSE"] --> B["Tokenizer / Chat Template"]
    B --> C["AsyncRequestManager"]
    C --> D["ModelRunner"]
    D --> E["FCFS Scheduler"]
    E --> F["ContinuousBatchEngine"]
    F --> G["Prefill / Prefix Cache"]
    F --> H["Ragged Paged Decode"]
    H --> I["CUDA Graph Dispatcher"]
    G --> J["Qwen / Llama Adapter + Model"]
    I --> J
    J --> K["Paged KV Block Pool"]
    J --> L["Token Event"]
    L --> C
    C --> M["JSON / SSE"]
    C --> N["Prometheus Metrics"]
```

核心所有权边界：

- API 负责协议、Tokenizer 和 SSE，不直接修改 KV；
- Manager 负责异步请求生命周期和 Token Event；
- ModelRunner 用单锁保护同步 Engine 状态；
- Scheduler 负责状态、Batch/Token/KV Admission 和终态释放；
- Paged KV 使用事务式 Prepare/Commit/Abort 管理物理 Block；
- CUDA Graph 只捕获 Shape/地址可控的 Decode 热路径。

## 已实现内容

### Model Runtime

- Hugging Face `config.json`、单文件/分片 safetensors、tokenizer 和 chat template；
- Llama/Qwen2/Qwen3 Adapter 与 Canonical Weight Names；
- 事务式 Strict Loader：missing/unexpected/collision/shape/dtype/tie 校验；
- Qwen2.5-0.5B、Qwen3-0.6B；
- MHA/GQA/MQA、QKV bias、显式 head dimension、Q/K Norm、RoPE；
- FP32/BF16/FP16；
- Full-Prefix、Prefill、单 Token Decode；
- Greedy、Temperature、Top-K、Top-P、Repetition Penalty、EOS/Stop 的离线生成路径。

### KV、调度与批处理

- Fixed Slot KV Cache 基线；
- `KVBlockPool`、`BlockAllocator`、`BlockTable`、`RequestKVState`；
- Paged KV allocate/append/free/reuse、OOM 和多层故障原子回滚；
- WAITING/RUNNING/FINISHED/CANCELLED/TIMEOUT/FAILED 状态机；
- FCFS、`max_batch_size`、Token Budget、KV Reservation；
- Continuous Batching、动态加入/退出、Prefill/Decode 混合调度；
- Context-bucket Ragged Decode；
- Exact Prefix KV LRU 与 one-hit admission filter。

### GPU 执行

- Batch×Context CUDA Graph Bucket；
- 静态输入/输出 Buffer、Lazy Capture、Replay/Fallback 指标；
- Ragged `position_ids`、BlockTable 和逐行 KV 事务；
- 自定义 CUDA 算子：RoPE+KV Append、RMSNorm、SwiGLU、Residual Add+RMSNorm；
- PyTorch fallback、opcheck/FakeTensor 和 Compute Sanitizer 验证。

### Serving 与工程化

- `/v1/completions`、`/v1/chat/completions`、`/v1/models`；
- `/health`、`/metrics` 和 SSE Streaming；
- Cancellation、Timeout、Queue Limit、Backpressure、Failure Cleanup、Graceful Shutdown；
- TTFT/TPOT/E2E/Queue/Prefill/Decode、Batch、KV、GPU Allocator、Graph 指标；
- Prometheus 和 Grafana 9 面板配置；
- 1/5/10/20 req/s deterministic open-loop benchmark；
- Transformers In-process 与 vLLM HTTP/SSE 对照；
- Dockerfile、Docker Compose 和 CPU/CUDA 分层 CI。

## Profile 驱动的优化结果

以下结果只在对应 Artifact 的模型、硬件和负载合同中成立。

| 优化 | 触发原因 | RTX 5060 结果 | 决策 |
|---|---|---|---|
| Ragged Paged Decode | Exact length 导致一轮多个 Decode Group 串行执行 | Groups `-56.6%`，Token throughput `+56.2%`，TPOT P95 `-63.8%` | 默认保留 |
| Prefill last-token projection | 生成只使用最后位置 Logits，完整 Vocab Projection 被丢弃 | P128 transient memory `-33.29 MB / -82.7%`，Logits diff `0` | 默认保留 |
| Exact Prefix KV Cache | Benchmark 中存在四个重复 Prompt | TTFT P95 `-70.5%`，E2E P95 `-58.7%` | 512 Token + one-hit filter |
| Adaptive Context Merge | 尝试继续减少 Graph Replay | TPOT P95 `+61.3%` | 默认关闭 |
| Graph 内 Argmax | 尝试减少一次 Graph 外 Reduction Launch | Throughput `-0.5%`，GPU memory `+24.4 MB` | 默认关闭 |
| Chunked Prefill C32 | 验证短上下文是否需要切块 | Throughput `-18.4%`，TTFT P95 `+397.1%` | 默认关闭 |

完整因果路线见 [优化技术路线](./docs/OPTIMIZATION_ROUTE.zh-CN.md)。

## 最终在线结果

合同：Qwen2.5-0.5B、BF16、4 个固定重复 Prompt、O16、Greedy、EOS disabled、B16/C128、
Ragged CUDA Graph、Prefix Cache 512；每档 20 measured + 4 warm-up。

| 输入速率 | Request throughput | Token throughput | TTFT P95 | TPOT P95 | E2E P95 | Queue P95 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 req/s | 1.04 req/s | 16.72 tok/s | 33.83 ms | 9.35 ms | 147.91 ms | 2.90 ms |
| 5 req/s | 5.13 req/s | 82.06 tok/s | 6.55 ms | 7.39 ms | 101.49 ms | 3.36 ms |
| 10 req/s | 10.03 req/s | 160.43 tok/s | 0.84 ms | 6.47 ms | 94.04 ms | 0.32 ms |
| 20 req/s | 18.09 req/s | 289.39 tok/s | 20.83 ms | 12.99 ms | 204.11 ms | 0.72 ms |

原始证据：
[final_repeated_qwen25_rtx5060_v2.json](./artifacts/final_release/final_repeated_qwen25_rtx5060_v2.json)。

### 与 Transformers / vLLM 的关系

M10 的较早版本在相同 HTTP/SSE 合同、20 req/s 下得到：

```text
NanoInfer: 146.31 tok/s
vLLM:      316.03 tok/s
```

同阶段 NanoInfer In-process 吞吐高于串行 Transformers，但明显低于 vLLM。后续 Ragged/Prefix
结果没有重新与同版本 vLLM 做完整单变量对照，因此不将最终 `289.39 tok/s` 与上述 vLLM 数字
直接比较。项目目标是理解和验证推理系统机制，不是制造“超过 vLLM”的结论。

## 正确性与测试

最终工程记录：

```text
Ruff: passed
Deployment contracts: 5/5
pytest: 172 passed, 1 deselected, 13 subtests
CUDA_LAUNCH_BLOCKING=1: 172 passed, 1 deselected, 13 subtests
Compute Sanitizer history: 21/21, 0 errors
```

`1 deselected` 是真实 SSE client-disconnect 精确门禁；清理逻辑已经实现，但该项没有在最终
合同中单独授权执行，因此保留为公开边界。

## 快速开始

### CPU 开发与测试

```bash
python -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[hf,serve,dev]'

NANOINFER_CI_CPU_ONLY=1 pytest -q
```

### 本地 HF 模型验证

模型权重不包含在仓库中。准备本地 Qwen2.5-0.5B 或 Qwen3-0.6B 目录后：

```bash
PYTHONPATH=src python scripts/run_hf_validation.py \
  --model-path /path/to/Qwen2.5-0.5B \
  --device cuda:0 \
  --dtype bfloat16 \
  --output artifacts/reproduction/hf_qwen25.json
```

### 构建 CUDA Extension

```bash
TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=4 \
python setup_cuda.py build_ext --inplace
```

`12.0` 对应本项目实测 RTX 5060；其他 GPU 请使用实际 Compute Capability。

### 启动 OpenAI-compatible Server

```bash
PYTHONPATH=src python scripts/serve_openai.py \
  --model-path /path/to/Qwen2.5-0.5B \
  --model-id qwen2.5-0.5b-nanoinfer \
  --device cuda:0 \
  --dtype bfloat16 \
  --max-batch-size 16 \
  --max-sequence-length 128 \
  --cache-capacity-tokens 4096 \
  --graph-mode auto
```

### Docker Compose

```bash
cp configs/serving.env.example .env
# 修改 .env 中的 NANOINFER_MODEL_DIR
docker compose up --build
```

服务：

```text
NanoInfer:  http://localhost:8000
Prometheus: http://localhost:9090
Grafana:    http://localhost:3000
```

部署细节见 [DEPLOYMENT.zh-CN.md](./docs/DEPLOYMENT.zh-CN.md)。

## 仓库结构

```text
src/nanoinfer/    Model、KV、Scheduler、Batching、Graph、Serving
csrc/             CUDA kernels 与 PyTorch registration
tests/            CPU/CUDA 单元和集成测试
scripts/          Validation、Profile、Benchmark、Serving
artifacts/        精选 RTX 5060 JSON/Markdown 证据
deploy/           Prometheus/Grafana 配置
docs/             架构、阶段报告、优化与部署文档
```

## 当前限制

- 单 GPU、单进程、单 Worker；
- 最终在线合同为 0.5B 模型和 C128，不代表长上下文性能；
- Ragged Decode 使用静态 Paged Gather + SDPA，不是 FlashInfer/vLLM 专用 Paged Attention；
- Exact Prefix Cache 只匹配完整 Prompt，不是 Radix/Trie 最长前缀缓存；
- Continuous Serving 当前以 Greedy 为稳定开放路径；
- INT4/W4A16、FP8 KV、Multi-worker、Router 和分布式 Serving 未实现；
- Docker/Compose 配置与静态合同已通过，但原 RTX 5060 WSL 环境当时没有 Docker daemon，
  三容器 live gate仍需在具备 Docker的 GPU主机补测；
- 不宣称达到或超过 vLLM 的通用生产性能。

## 文档

- [优化技术路线](./docs/OPTIMIZATION_ROUTE.zh-CN.md)
- [最终优化报告](./docs/FINAL_OPTIMIZATION_RELEASE_REPORT.zh-CN.md)
- [架构](./docs/ARCHITECTURE.md)
- [HF/Qwen 验证](./docs/HF_QWEN_VALIDATION.md)
- [在线 Benchmark](./docs/M10_ONLINE_BENCHMARK_REPORT.zh-CN.md)
- [Ragged Decode 报告](./docs/M12_RAGGED_PAGED_DECODE_OPTIMIZATION_REPORT.zh-CN.md)
- [Prefix Cache 报告](./docs/M12_PREFIX_CACHE_OPTIMIZATION_REPORT.zh-CN.md)
- [部署](./docs/DEPLOYMENT.zh-CN.md)
- [验证方式](./docs/VALIDATION.md)

`docs/TECHNICAL_REPORT.zh-CN.md`、`docs/PERFORMANCE.md` 等文件记录 M0 单请求基线阶段；阅读时
应结合最终优化报告，不应把历史阶段的“未实现”条目理解为当前状态。

## License

[MIT](./LICENSE)
