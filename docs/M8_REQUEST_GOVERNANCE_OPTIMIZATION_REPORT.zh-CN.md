# NanoInfer M8：生产级请求管理优化报告

更新日期：2026-08-08  
状态：**实现与五类故障矩阵已通过；SSE 断连自动取消测试待用户授权复跑**

## 1. 为什么 Serving 之后必须先做请求治理

M7 已能接收异步 HTTP/SSE 请求，但“能接收请求”不等于“能安全地拒绝和终止请求”。如果
缺少治理层，会出现：

- 客户端无限提交导致内存和 Waiting Queue 无界增长；
- 请求超时后仍占用 KV Block 和 GPU iteration；
- SSE 客户端断开后生成继续运行；
- uvicorn shutdown 直接丢下 Future、Slot 和 KV reservation；
- Decode/OOM 异常只返回 500，却没有证明资源被释放。

M8 的判断指标因此是终态不变量，而不是 token throughput：每一种异常后都必须满足
`active=0、allocated_blocks=0、used_tokens=0、reserved_kv_tokens=0`。

## 2. 优化方案

### 2.1 RequestManagerConfig

新增三个服务级约束：

- `max_queue_size`：最大 in-flight 请求数；
- `default_timeout_s`：默认请求 deadline；
- `shutdown_grace_s`：优雅排空窗口。

Server CLI 对应提供 `--max-queue-size`、`--request-timeout` 和 `--shutdown-grace`。

### 2.2 Backpressure 与 Admission

提交使用 `asyncio.Lock` 形成原子检查：

```text
检查 manager 是否 accepting
  → 计算 non-terminal handles
  → 超过 max_queue_size：拒绝，不进入 Scheduler
  → 否则执行 Scheduler submit
```

Queue full 返回 HTTP 429 和 `Retry-After: 1`，并累计 rejected counter。Scheduler 原有的
Batch/Token/KV 三重 Admission 继续作为第二层容量门禁。

### 2.3 Cancellation

`ModelRunner.cancel` 在同一 Engine 锁内检查 Request 是否已终态，再调用 Scheduler 的
`cancel`。WAITING 从队列移除；RUNNING 立即释放 Slot、Paged KV Block 和 reservation。

API 增加：

```text
DELETE /v1/requests/{request_id}
```

重复取消已终态请求返回 `cancelled=false`，未知 ID 返回 404。

### 2.4 Timeout

每个 RequestHandle 保存绝对 deadline。Worker 在 iteration 前后检查过期请求，使长请求
不会在下一轮继续进入 Decode。Timeout 通过 Scheduler 统一转为 TIMEOUT 并释放资源；
非流式 HTTP 映射为 504。

Timeout 只能在一次正在执行的 GPU step 返回后生效，不能强行中断正在运行的 CUDA Kernel。
这是单 GPU 同步 Runner 的明确边界。

### 2.5 Client disconnect cleanup

- 非流式请求在等待 Future 时轮询 `Request.is_disconnected()`；
- SSE async generator 在 `finally` 中检查 Handle，若仍未终态则自动 cancel；
- 累计 token decode 仍保证已发送 delta 的 tokenizer 语义。

### 2.6 Graceful shutdown

Shutdown 顺序：

```text
停止接收新请求
  → 唤醒 worker
  → grace window 内继续排空
  → 超时则取消全部 non-terminal 请求
  → 发布终态 Event/Future
  → 等待 worker 退出
```

Future 安装 done callback 消费无人监听的异常，避免客户端已离线时产生
“Future exception was never retrieved”。

## 3. 故障矩阵结果

服务器环境：PyTorch `2.13.0+cu130`，主机 GPU RTX 5060。治理矩阵使用小型 CPU 模型隔离
控制面语义；CUDA/模型回归由全量测试覆盖。

| 场景 | 终态 | 关键指标 | 资源清理 |
|---|---|---|---|
| 用户 Cancellation | CANCELLED | cancelled=1 | 全部为 0 |
| Deadline Timeout | TIMEOUT | timeout=1 | 全部为 0 |
| Queue Limit | REJECTED | rejected=1 | 全部为 0 |
| Decode Failure | FAILED | failed=1 | 全部为 0 |
| Shutdown grace expired | CANCELLED | cancelled=1 | 全部为 0 |

每个场景均满足：

```text
active_requests = 0
allocated_blocks = 0
used_tokens = 0
reserved_kv_tokens = 0
```

原始证据：

- `artifacts/m8_request_governance/request_governance_rtx5060_v1.json`；
- `scripts/run_request_governance_validation.py`；
- `tests/test_serving.py`。

## 4. 可观测状态

`/metrics` 新增：

- `nanoinfer_requests_cancelled_total`；
- `nanoinfer_requests_timeout_total`；
- `nanoinfer_requests_rejected_total`；
- waiting/running/active；
- KV used/capacity/utilization；
- CUDA Graph capture/replay/fallback。

M9 已将这些当前值扩展为 Prometheus Histogram/Counter/Gauge、请求时间线与 Grafana
Dashboard，详见 `M9_OBSERVABILITY_OPTIMIZATION_REPORT.zh-CN.md`。

## 5. 当前限制

- Queue Limit 当前定义为全部 non-terminal in-flight，而不只是 WAITING；这是更保守的服务
  内存背压策略；
- 没有请求优先级、preemption 或 KV swap；
- 正在执行的单次 GPU iteration 不可抢占；Timeout/Cancellation 在 step 边界生效；
- 断连检测依赖 ASGI Server 正确传播 disconnect/generator close；
- multi-worker/Router 下的全局 Queue Limit 不在单进程 M8 范围；
- M8 不宣称延迟收益，目标是异常情况下的状态一致性和资源安全。

## 6. 下一步

断连门禁保持待授权；不依赖该门禁的 M9 Observability 已完成。下一工程阶段为 M10
Online Benchmark：

1. 1/5/10/20 req/s 开环发压；
2. TTFT/TPOT/E2E/Queue P50/P95/P99；
3. request/token throughput 与 failure rate；
4. NanoInfer/PyTorch/vLLM 公平对比；
5. 自动生成 JSON 与 Markdown 报告。
