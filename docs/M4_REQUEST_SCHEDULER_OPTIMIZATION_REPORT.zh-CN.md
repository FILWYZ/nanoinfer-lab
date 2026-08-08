# NanoInfer M4：Request Scheduler 优化工程报告

更新日期：2026-08-08  
工程状态：**代码、RTX 5060 验证与文档已完成；统一教学暂缓到主体优化完成后**

## 1. 结论

M4 在 M3 Paged KV 之上增加了请求调度与资源所有权层，完成：

- 完整 Request 数据结构；
- `WAITING / RUNNING / FINISHED / CANCELLED / TIMEOUT / FAILED` 状态；
- Waiting Queue、Running Queue 和严格 FCFS；
- `max_batch_size`、`max_num_tokens`、KV Capacity 三重准入；
- 最坏长度 KV Reservation，避免请求运行中途才发现容量不足；
- Prefill/Decode 执行失败自动转为 FAILED；
- 所有终态统一释放 cache slot、Paged Block 和 Scheduler reservation；
- request count、queue latency、KV reservation utilization 等快照指标；
- CPU、RTX 5060 FP16、异常注入和全量回归证据。

RTX 5060 最终结果：

| 指标 | 结果 |
|---|---:|
| 200 轮、每轮 8 请求的 Schedule P50 | `7.618 μs` |
| Schedule P95 | `11.086 μs` |
| Schedule 最大值 | `109.415 μs` |
| Token Budget FCFS 顺序 | 通过 |
| KV Capacity 执行前阻塞 | 通过 |
| Decode 故障 → FAILED | 通过 |
| 故障后 Scheduler reserved KV | `0` |
| 故障后 Paged allocated blocks | `0` |
| 普通全量回归 | `117 passed, 13 subtests passed` |
| `CUDA_LAUNCH_BLOCKING=1` | `117 passed, 13 subtests passed` |

M4 的主要收益是 **可预测的容量、安全的生命周期和后续动态批处理所需的控制面**，不是
GPU Kernel 加速。调度开销处于微秒级，远低于当前毫秒级 Prefill/Decode，但只有加入
M5 Continuous Batching 后才能测量真实请求吞吐提升。

## 2. 为什么 M3 后必须做 Scheduler

M3 允许这样配置：

```text
max_batch_size × max_sequence_length > physical KV pool tokens
```

这是 Paged KV 提高显存利用率的关键，但也意味着 Runtime 不再无条件保证所有请求都能
同时达到最大长度。M3 只有 BlockAllocator 的被动 OOM：调用者先 lease slot、开始执行，
直到追加 KV 时才可能发现 Block 不够。

M3 后仍存在四个结构性问题：

1. 调用者手工 lease/release，资源所有者不唯一；
2. 没有 WAITING Queue，容量不足只能直接失败；
3. 没有 Token Budget，单轮 Prefill 可能过大；
4. 异常、取消和超时没有统一终态释放协议。

因此下一优化方向由依赖关系和风险指标共同决定：先建立 Scheduler 控制面，再做动态
批处理；否则 Continuous Batching 不知道哪些请求可以进入 Batch，也无法证明异常后不
泄漏 KV。

## 3. 用什么指标判断优化是否成功

本阶段使用以下指标，而不是仅判断“能否排队”：

1. Waiting/Running/各终态请求数是否一致；
2. 严格 FCFS 是否会绕过队首请求；
3. 单轮 admitted prompt tokens 是否超过 `max_num_tokens`；
4. Running 数是否超过 `max_batch_size`；
5. `reserved_kv_tokens` 是否超过物理 KV capacity；
6. 容量不足是否在模型执行前给出明确 `block_reason`；
7. FINISHED/CANCELLED/TIMEOUT/FAILED 后 reservation、slot、Block 是否全部归零；
8. Queue latency 是否可记录；
9. 调度决策的 P50/P95 开销；
10. Scheduler 接入后全量模型与 CUDA 回归是否保持通过。

## 4. Request 数据结构与状态机

Request 保存：

- `request_id`；
- `prompt_token_ids`；
- `max_new_tokens`；
- 当前 `status`；
- 创建、调度和结束时间；
- KV reservation；
- RUNNING 时绑定的 cache slot；
- terminal detail。

状态转换：

```mermaid
stateDiagram-v2
    [*] --> WAITING: submit
    WAITING --> RUNNING: FCFS admission
    WAITING --> CANCELLED: cancel
    WAITING --> TIMEOUT: timeout
    WAITING --> FAILED: fail
    RUNNING --> FINISHED: finish
    RUNNING --> CANCELLED: cancel
    RUNNING --> TIMEOUT: timeout
    RUNNING --> FAILED: execution error / fail
    FINISHED --> [*]
    CANCELLED --> [*]
    TIMEOUT --> [*]
    FAILED --> [*]
```

终态不能再次转换，FINISHED 只能从 RUNNING 进入。这样能尽早暴露重复完成、重复释放等
调用错误。

## 5. 三重 Admission Budget

### 5.1 Batch Budget

```text
running_requests < scheduler.max_batch_size
```

Scheduler 的 max batch 不能大于 Runtime 可 lease 的 request states。

### 5.2 Token Budget

```text
sum(newly_admitted.prompt_tokens) <= max_num_tokens
```

M4 尚无 Chunked Prefill，因此单个 prompt 大于 `max_num_tokens` 会在 submit 阶段明确
拒绝，而不是永久停在队首。

### 5.3 KV Capacity Budget

Paged backend 的单请求最坏预留：

```text
max_total_tokens = prompt_tokens + max_new_tokens

reserved_kv_tokens = ceil(max_total_tokens / block_size) × block_size
```

Fixed backend 则每个请求预留完整 `max_sequence_length`。准入条件：

```text
request.reserved_kv_tokens <= total_kv_tokens - current_reserved_kv_tokens
```

M4 采用最坏长度预留。它比较保守，但提供一个重要不变量：只要没有外部组件绕过
Scheduler 占用 Cache，已接纳请求就能生成到声明的 `max_new_tokens`，不会因为自身 KV
增长在中途 OOM。

## 6. 严格 FCFS 与队首阻塞

Scheduler 只检查 Waiting Queue 队首。队首因 Token 或 KV Budget 无法进入时，不会跳过
它接纳后面的小请求。

优点：

- 顺序明确，容易验证；
- 不会让大请求被小请求长期饿死；
- 为后续策略 A/B 提供简单基线。

代价：

- 可能产生 Head-of-Line Blocking；
- 资源利用率不一定最优。

后续若增加优先级、Shortest-Job-First 或 Age-based 策略，必须与此 FCFS 基线比较公平性、
吞吐和 P99 queue latency，不能直接删除基线。

## 7. 统一资源释放

Scheduler 成为 Request 生命周期和 cache slot 的唯一所有者。RUNNING 请求进入任何终态时：

1. 调用 Cache release；
2. Paged Cache 释放该 Request 的全部 Block；
3. 从 Running Queue 删除；
4. 扣除 Scheduler KV reservation；
5. 清除 Request 的 slot id；
6. 写入终态、结束时间和 detail。

`execute_prefill` 和 `execute_decode` 包含异常边界。模型执行失败时自动调用 `fail`，因此
模型 KV append 的事务回滚和 Scheduler 的 Request 释放形成两层保护：

```text
Model abort pending append
  → Cache release committed blocks/request state
  → Scheduler release worst-case reservation
  → Request = FAILED
```

## 8. RTX 5060 实测

环境：PyTorch `2.13.0+cu130`、CUDA `13.0`、RTX 5060、FP16。

### 8.1 Token Budget + FCFS

Workload：

| Request | Prompt | Max New | KV Reservation |
|---|---:|---:|---:|
| r1 | 6 | 2 | 8 |
| r2 | 5 | 3 | 8 |
| r3 | 4 | 4 | 8 |

`max_num_tokens=10`：

- Round 1：只接纳 r1，队首 r2 因剩余 Token Budget 不足被阻塞；
- Round 2：接纳 r2+r3，共 9 prompt tokens；
- 完成后 waiting/running/reserved/allocated blocks 全部为 0；
- 确定性 queue latency 为 `50 ms / 99 ms / 98 ms`。

### 8.2 KV Admission

物理 Pool 16 tokens：

- large 预留 12，先进入 RUNNING；
- blocked 需要 8，但只剩 4，因此在执行前返回 `kv_capacity`；
- large 完成并释放后，blocked 下一轮进入；
- 最终 free KV 恢复 16，allocated blocks 为 0。

### 8.3 故障释放

请求 Prefill 后人为提交越界 Decode token：

- 捕获 ValueError；
- Request 状态变为 FAILED；
- Scheduler reserved KV = 0；
- Paged allocated blocks = 0；
- used tokens = 0。

### 8.4 调度开销

200 轮，每轮 submit 8 个请求，测量 `schedule()`：

| Percentile | 时间 |
|---|---:|
| P50 | `7.618 μs` |
| P95 | `11.086 μs` |
| Max | `109.415 μs` |

这是控制面微基准，不包含模型执行、tokenizer、网络或队列等待。它只说明当前 Python FCFS
扫描和资源绑定不是毫秒级 GPU 执行的主要瓶颈，不能据此宣称在线吞吐已经提高。

## 9. 测试门禁

新增覆盖：

- strict FCFS 与 Token Budget；
- Batch Budget；
- KV Reservation 阻塞和释放后重试；
- Fixed/Paged 两种 reservation 语义；
- 非法、重复、超长请求；
- Prefill/Decode/Finish 正常生命周期；
- Prefill/Decode 异常自动 FAILED；
- WAITING/RUNNING 的取消与超时；
- 重复终态转换；
- RTX 5060 FP16 Scheduler → Prefill → Decode → Finish → Block 归零。

最终：

```text
pytest:                     117 passed, 13 subtests passed
CUDA_LAUNCH_BLOCKING=1:     117 passed, 13 subtests passed
Ruff:                       passed
```

## 10. 可复现命令

```bash
cd /home/asus/CUDA/CUDA1/cuda-llm-kernels/NanoInfer

PYTHONPATH=src \
/home/asus/CUDA/CUDA1/cuda-llm-kernels/.venv/bin/python \
  -m pytest tests/test_scheduler.py -q

/home/asus/CUDA/CUDA1/cuda-llm-kernels/.venv/bin/python \
  scripts/run_scheduler_validation.py \
  --device cuda:0 \
  --dtype float16 \
  --overhead-rounds 200 \
  --output artifacts/m4_scheduler/scheduler_rtx5060_fp16_v1.json
```

## 11. 当前限制

1. Scheduler 只负责准入和单请求执行桥接，尚未形成每轮动态 Batch；
2. Running request 使用最坏长度 KV 预留，安全但可能过度保守；
3. 没有 Chunked Prefill，因此 prompt 必须一次放入 Token Budget；
4. Strict FCFS 存在队首阻塞；
5. 没有优先级、抢占或动态降级；
6. Queue/Running 仍由单线程所有者管理，尚未加入异步锁；
7. Cancellation/Timeout 状态和释放语义已存在，但网络断连和真正 deadline 驱动留给生产治理阶段。

## 12. 下一步：M5 Continuous Batching

M4 已回答“谁能进入运行集合、资源由谁释放”；M5 要回答“每个 Decode iteration 里，哪些
请求组成当前 Batch”。

下一步顺序：

1. 定义 iteration 级 ScheduledBatch；
2. 允许不同 logical length 的 Request 同时处于 RUNNING；
3. 每轮动态加入新 Prefill 请求；
4. 每轮移除完成请求并立即回收 Block；
5. 支持 Prefill/Decode 混合调度；
6. 将最坏长度 reservation 逐步改为 iteration/Block 级动态预算；
7. 测量 Batch size、request throughput、token throughput 和 queue latency；
8. 以现有 FCFS 和单请求执行作为正确性/性能基线。

Paged Attention CUDA Kernel 暂不提前实现。Continuous Batching 会确定真实 BlockTable
访问模式和 Batch shape，之后再通过 Profile 判断 gather、Attention 或 launch overhead
中哪个值得优化。

## 13. 后续统一教学入口

按用户要求，当前只推进工程，不开始检测。主体优化完成后，M4 教学需要能解释：

1. 为什么 Paged KV overcommit 必须配 Scheduler；
2. Batch、Token、KV Budget 分别约束什么；
3. 为什么 M4 使用最坏长度 reservation；
4. FCFS 为什么公平但可能降低利用率；
5. 模型事务回滚和 Scheduler 生命周期释放有什么区别；
6. 为什么微秒级 schedule 开销不能证明在线吞吐提升；
7. M5 为什么要从静态 Running Set 进化为 iteration 级动态 Batch。
