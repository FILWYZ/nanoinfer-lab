# NanoInfer M9：Observability 优化报告

更新日期：2026-08-08  
状态：**工程已通过；M8 SSE 断连门禁仍待用户授权复跑；统一教学待主体优化完成后进行**

## 1. 为什么选择 Observability

M3–M8 已经具备 Paged KV、Scheduler、Continuous Batching、CUDA Graph、OpenAI Serving
和请求治理，但此前只能回答“请求是否成功”，不能持续回答：

- 慢在排队、Prefill 还是 Decode；
- 用户多久看到首 token，后续 token 是否稳定；
- Scheduler 是否形成了有效 Batch；
- KV 容量、GPU allocator 和 CUDA Graph 是否处于预期状态；
- cancellation、timeout、failure 后是否真的释放资源。

因此 M9 不是以更高 Tokens/s 为目标的计算优化，而是建立后续 M10 在线 Benchmark、M11
部署和 Profile 驱动优化的测量基础。选择方向的判断指标是“关键生命周期是否可测、指标语义
是否明确、抓取成本是否有界、指标能否在真实模型请求中闭环”。

## 2. 指标语义

### 2.1 请求时间线

每个请求从 `submit` 建立 timeline：

```text
created ── queue ── first token ── token ... token ── terminal
   │                    │               │                │
   └────── TTFT ────────┘               └──── E2E ───────┘
                        └── TPOT：相邻输出 token 的时间间隔
```

- **TTFT**：请求创建到首 token 发布；包含排队、Prefill 和首轮调度；
- **TPOT**：同一请求相邻输出 token 的发布时间差；首 token 不计入 TPOT；
- **E2E**：请求创建到 FINISHED/CANCELLED/TIMEOUT/FAILED 终态；
- **Queue latency**：Scheduler 记录的 WAITING 到首次 RUNNING 的时间；
- **Prefill/Decode latency**：每个 Execution Group 实际执行调用的 wall time；
- **Batch size observed**：每个 worker iteration 实际处理的 Request 数。

所有延迟以秒输出为 Prometheus Histogram，Grafana 使用累计 Bucket 计算
P50/P95/P99。在线报告的分位数必须来自足够样本；本阶段 4 请求实测只验证采集闭环，不宣称
稳定的生产 SLA。

### 2.2 Counter 与 Gauge

Counter 覆盖 submitted/completed/failed/cancelled/timeout/rejected、输入/输出 token、worker
iteration 和 CUDA Graph capture/replay/fallback。

Gauge 覆盖 waiting/running/active request、KV used/capacity/utilization、最近一次 Batch、10 秒
滑动窗口 token throughput，以及 PyTorch CUDA allocator 的 allocated/reserved bytes。

GPU 内存指标不是 NVML 的整卡显存占用；它只反映当前进程的 PyTorch allocator。整卡显存、
温度和功耗可在部署阶段接入 DCGM Exporter，不在 M9 虚标实现。

## 3. 优化方案

### 3.1 Engine 原生阶段计时

`ContinuousBatchEngine` 的 `ExecutionGroup` 新增 `duration_s`，计时边界包住真实
`_execute_prefill_group` / `_execute_decode_group`。这样指标来自 Runtime 的真实执行分组，
而不是 API 层猜测阶段耗时。

### 3.2 线程安全的 Metrics Registry

`NanoInferMetrics` 由 `AsyncRequestManager` 持有，所有 timeline、counter、histogram 和滑动
窗口由同一把 `RLock` 保护。Manager 在以下事件更新指标：

1. Admission 成功后登记请求；
2. worker iteration 结束后登记 phase latency、batch 和输入 token；
3. token 发布时登记 TTFT/TPOT、输出 token 和 throughput；
4. 请求进入终态时登记 E2E/queue，并立即删除 request timeline。

### 3.3 有界 Histogram

初版为了便于验证保存全部原始样本，并在每次 `/metrics` 抓取时重新扫描 Bucket。生产审计
后改为：

- observe 时直接更新累计 Bucket、count 和 sum；
- `/metrics` 读取为 `O(bucket_count)`，不随请求总数线性增长；
- 仅保留最多 100,000 个诊断样本供本地 snapshot/benchmark 使用；
- Prometheus 累计值不受诊断样本淘汰影响；
- 请求终态后 timeline 立即释放，避免服务长期运行时内存随请求数增长。

### 3.4 Prometheus 与 Grafana

`GET /metrics` 输出 Prometheus text exposition。仓库新增：

- Prometheus scrape 配置；
- Grafana datasource/dashboard provisioning；
- 9 面板 Overview Dashboard；
- TTFT/TPOT/E2E/Queue/Prefill/Decode Histogram quantile；
- Request、throughput、Batch、KV 和 GPU allocator 面板。

本阶段验证指标文本和 Dashboard JSON/PromQL 契约；Prometheus/Grafana 容器的一键启动和
真实 scrape 属于 M11 Docker Compose 门禁。

## 4. RTX 5060 真实模型验证

环境与 Workload：

```text
Model: Qwen2.5-0.5B
Device: NVIDIA GeForce RTX 5060
PyTorch/CUDA: 2.13.0+cu130 / 13.0
DType: BF16
Requests: 4 concurrent
max_batch_size: 2
max_new_tokens: 4/request
Paged KV capacity: 256 tokens
CUDA Graph: auto
```

### 4.1 生命周期与资源结果

| 指标 | 结果 |
|---|---:|
| submitted / completed / failed | 4 / 4 / 0 |
| output tokens | 16 |
| worker iterations | 8 |
| observed batch P50/P95 | 2 / 2 |
| terminal active/waiting/running | 0 / 0 / 0 |
| terminal KV used/capacity | 0 / 256 |
| CUDA Graph capture/replay/fallback | 1 / 6 / 0 |
| GPU allocated/reserved | 1,200,870,912 / 1,497,366,528 bytes |

### 4.2 本次功能 Workload 的延迟观测

| 指标 | 样本数 | P50 | P95 | P99 |
|---|---:|---:|---:|---:|
| TTFT | 4 | 517.98 ms | 518.34 ms | 518.34 ms |
| TPOT | 12 | 6.03 ms | 176.43 ms | 176.43 ms |
| E2E | 4 | 535.76 ms | 536.11 ms | 536.11 ms |
| Queue | 4 | 189.92 ms | 493.80 ms | 493.80 ms |
| Prefill group | 2 | 24.09 ms | 303.52 ms | 303.52 ms |
| Decode group | 6 | 5.54 ms | 175.85 ms | 175.85 ms |

首轮包含模型 warm-up/CUDA Graph capture，因此小样本 P95 较高。这正说明 M10 必须区分
warm-up 与 steady-state，并用 1/5/10/20 req/s 的足够样本报告分位数，不能把本表包装成
性能结论。

Prometheus 10 类必需指标全部存在，text exposition 为 8,021 bytes；Grafana Dashboard
包含 9 个面板和 11 条 `histogram_quantile` 查询，配置 JSON/YAML 解析通过。

## 5. 测试与复现

新增测试覆盖：

- Histogram 累计 Bucket、sum/count 与有界样本一致性；
- TTFT/TPOT/E2E/Queue/Prefill/Decode/Batch 时间线；
- terminal timeline 释放；
- 完整 Prometheus 指标面；
- API `/metrics` 与 Manager 状态一致；
- Continuous Engine phase duration；
- Grafana Dashboard/PromQL 契约；
- 真实 Qwen BF16/CUDA Graph 并发闭环。

回归结果：

```text
Ruff（M9 变更范围）：passed
普通模式：146 passed, 1 deselected, 13 subtests passed
CUDA_LAUNCH_BLOCKING=1：146 passed, 1 deselected, 13 subtests passed
```

`1 deselected` 是 M8 的 SSE client-disconnect cleanup 复跑门禁；此前远端执行授权链路中断，
当前按约定不绕过，等待用户显式允许后单独执行。M9 自身测试与真实模型门禁均已通过。

生成 Artifact：

```bash
PYTHONPATH=NanoInfer/src .venv/bin/python \
  NanoInfer/scripts/run_observability_validation.py \
  --model-path models/Qwen2.5-0.5B \
  --output NanoInfer/artifacts/m9_observability/qwen25_observability_rtx5060_v1.json
```

## 6. 当前边界

- 指标 registry 为单进程内存实现；multi-worker 聚合尚未实现；
- 10 秒 throughput gauge 适合实时观察，长期报表应使用 Prometheus
  `rate(nanoinfer_tokens_emitted_total[...])`；
- `current_batch_size` 表示最近一次 iteration，不是 GPU 正在执行时的瞬时采样；
- Histogram Bucket 为通用秒级范围，M10 后可按真实分布调整；
- 无 OpenTelemetry Trace、DCGM Exporter、日志关联 ID 和持久化；
- 本阶段未启动真实 Prometheus/Grafana 容器，M11 负责 Compose 集成门禁。

## 7. 下一步

M10 Online Benchmark：

1. 定义可复现 prompt/output workload 和 warm-up；
2. 以 1/5/10/20 req/s 开环发压；
3. 输出 TTFT/TPOT/E2E/Queue P50/P95/P99；
4. 输出 request throughput、token throughput、失败率和 achieved request rate；
5. 同模型、同数据、同采样语义对比 NanoInfer、PyTorch 和 vLLM；
6. 自动生成 JSON 与 Markdown Benchmark Report；
7. 用 Profile 判断 M12 应先做 Prefix Cache、Chunked Prefill、量化还是新的 CUDA Kernel。
