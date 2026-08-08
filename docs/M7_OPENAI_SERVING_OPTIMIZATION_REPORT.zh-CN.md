# NanoInfer M7：OpenAI-compatible Serving 优化报告

更新日期：2026-08-08  
状态：**工程已通过；统一教学、检测、纠错与面试模板待主体优化完成后进行**

## 1. 为什么现在做 Serving

M1–M6 已经形成 Model、Paged KV、Scheduler、Continuous Batching 和 CUDA Graph 热路径，
但调用者仍必须在 Python 进程里直接操作 Tensor。没有 Serving 层就无法验证：

- 在线请求能否真正进入 Scheduler/Continuous Engine；
- 多个异步客户端是否共享同一个 GPU Runtime；
- token 是否能逐步流式返回；
- API、Tokenizer 和 ModelRunner 是否解耦；
- 后续 cancellation、timeout、backpressure、metrics 和在线 Benchmark 应落在哪一层。

因此 M7 的优化目标不是新的 CUDA Kernel，而是把离线 Runtime 变成可访问、可批处理且有
明确所有权边界的推理服务。

## 2. 架构方案

```text
OpenAI HTTP / SSE
        ↓
FastAPI API Adapter
        ↓
AsyncRequestManager
        ↓
ModelRunner（单锁拥有同步 Engine）
        ↓
ContinuousBatchEngine
        ↓
Scheduler → Paged KV → CUDA Graph Decode
```

### 2.1 API 与 Engine 解耦

`api.py` 只负责：

- OpenAI 请求字段校验；
- prompt/chat template Tokenization；
- 内部 CompletionResult 到 OpenAI JSON/SSE 的转换；
- HTTP 错误码和基础 Prometheus exposition。

它不直接操作 Cache、Scheduler 或 CUDA。

### 2.2 Async Request Manager

`AsyncRequestManager` 为每个请求创建：

- 一个最终 `CompletionResult` Future；
- 一个有序 `StreamEvent` Queue；
- emitted token cursor。

后台 worker 在有请求时调用同步 Engine 的 iteration step，并把本轮新增 token 发布给 Future
与 SSE 消费者。多个客户端因此仍进入同一个 Continuous Batching Engine，而不是每个 HTTP
请求各自创建模型实例。

### 2.3 ModelRunner 所有权

PyTorch/CUDA Engine 保持同步，`ModelRunner` 使用一把线程锁串行化 submit、step、snapshot
和 metrics。异步层通过 `asyncio.to_thread` 调用它，避免阻塞 FastAPI event loop，同时防止
两个线程并发修改 Scheduler、RequestState 或 KV BlockTable。

### 2.4 Streaming

SSE 不是逐 token 直接 decode，而是维护累计 token IDs：

```text
decode(all_generated_tokens) - previous_rendered_prefix = 本次 delta
```

这避免 BPE/byte tokenizer 在单 token decode 时产生错误空格或 Unicode 替换字符。终态发送
带 `finish_reason` 的 chunk，随后发送 `data: [DONE]`。

## 3. 已实现端点

- `POST /v1/completions`；
- `POST /v1/chat/completions`；
- `GET /v1/models`；
- `GET /health`；
- `GET /metrics`；
- completions/chat 的 SSE Streaming。

`serve_openai.py` 可直接从本地 HF `config.json`、safetensors 和 tokenizer 构建服务，并可
选择 `graph-mode=off/auto/cuda_graph/eager_static`。

## 4. 真实 Qwen / RTX 5060 结果

配置：

```text
Model: Qwen2.5-0.5B
Device: NVIDIA GeForce RTX 5060
DType: BF16
Paged KV: block_size=16, capacity=256 tokens
Runtime: max_batch=2, max_sequence=128
CUDA Graph: auto
```

真实模型 ASGI 验证：

| Endpoint | 状态 | 关键结果 |
|---|---:|---|
| `/health` | 200 | `status=ok` |
| `/v1/models` | 200 | 正确返回模型 ID |
| `/v1/completions` | 200 | prompt 6、completion 4 tokens |
| `/v1/chat/completions` | 200 | assistant message、completion 4 tokens |
| SSE completion | 200 | 4 个 JSON chunk，最终 `[DONE]` |
| `/metrics` | 200 | 请求、token、KV、Graph 指标可读 |

最终指标：

```text
submitted/completed/failed: 3 / 3 / 0
emitted tokens:             11
active/waiting/running:     0 / 0 / 0
KV used/capacity:           0 / 256
CUDA Graph:                 2 captures / 8 replays / 0 fallbacks
```

同一构建还通过真实 uvicorn `127.0.0.1` 回环，curl 实测 completion、chat、SSE、models、
health 和 metrics 全部成功。Artifact 中的单请求延迟仅用于功能证据；公平 Online Serving
P50/P95/P99 与 request-rate 测试属于 M10，不在 M7 宣称吞吐结论。

## 5. 验证结果

新增测试覆盖：

- Future 与 SSE 看到完全相同、有序的 token；
- 多个异步请求全部完成并释放 Paged KV；
- completions/chat 非流式响应；
- SSE `[DONE]`；
- models/health/metrics；
- 不支持的 continuous sampling 显式返回 400；
- Graph Bucket Builder 的非 2 次幂 runtime 边界。

全量回归：

```text
普通模式：136 passed
CUDA_LAUNCH_BLOCKING=1：136 passed
本轮 Ruff：passed
```

## 6. 当前边界

- Continuous Serving 当前只开放 greedy；Temperature/Top-K/Top-P 已存在于离线 Generation，
  但尚未接入每 Request 的 Continuous Batch Sampling State；
- 文本 `stop` 暂时显式拒绝，避免“接口接收但实际不停止”的虚假兼容；
- Request Cancellation、Timeout、Queue Limit、Backpressure、Client disconnect cleanup 和
  Graceful shutdown 属于 M8；
- `/metrics` 当前是核心计数和 KV/Graph 状态，完整 TTFT/TPOT/Queue latency Histogram 与
  Prometheus/Grafana 属于 M9；
- TestClient 依赖链在当前 Starlette 版本产生 `httpx` deprecation warning，不影响真实
  uvicorn；后续部署依赖锁定阶段统一处理；
- 单进程单 GPU，不含认证、TLS、multi-worker 或 Router。

## 7. 复现

安装：

```bash
pip install -e "NanoInfer[serve]"
```

启动：

```bash
PYTHONPATH=NanoInfer/src .venv/bin/python NanoInfer/scripts/serve_openai.py \
  --model-path models/Qwen2.5-0.5B \
  --model-id qwen2.5-0.5b-nanoinfer \
  --device cuda:0 --dtype bfloat16 \
  --max-batch-size 2 --max-sequence-length 128 \
  --cache-capacity-tokens 256 --graph-mode auto
```

生成 Artifact：

```bash
PYTHONPATH=NanoInfer/src .venv/bin/python NanoInfer/scripts/run_serving_validation.py \
  --model-path models/Qwen2.5-0.5B \
  --graph-mode auto \
  --output NanoInfer/artifacts/m7_serving/qwen25_openai_serving_rtx5060_v1.json
```

## 8. 下一步

M8 生产级请求管理：

1. WAITING/RUNNING cancellation；
2. request timeout；
3. admission control 与 queue limit；
4. backpressure；
5. client disconnect cleanup；
6. OOM/failure 自动回收；
7. graceful shutdown；
8. 并发状态竞争与资源泄漏故障注入。

