# NanoInfer M3：Paged KV Cache 优化工程报告

更新日期：2026-08-08  
工程状态：**代码与 RTX 5060 门禁已通过，个人教学验收待进行**

## 1. 结论先行

本阶段将 NanoInfer 原有的固定 Slot KV Cache 扩展为可选择的 Paged KV Cache，完成了：

- `KVBlockPool`：跨请求共享的物理 K/V Block 池；
- `BlockAllocator`：全有或全无的 Block 分配与确定性复用；
- `BlockTable`：请求逻辑 token block 到物理 block 的映射；
- `RequestKVState`：请求长度、BlockTable 和 pending append 状态；
- Request 级 `allocate / append / free / reuse`；
- 跨 Block Prefill/Decode；
- 分配不足时的显式 OOM、事务回滚和资源释放；
- Fixed/Paged 统一缓存接口和运行时选择；
- Pool utilization、Block reservation efficiency、物理字节数等指标；
- CPU、CUDA FP16、异常注入、全量回归和可复现实测 Artifact。

RTX 5060 的最终 v2 结果：

| 指标 | Fixed Slot | Paged KV | 结论 |
|---|---:|---:|---|
| Fixed/Paged logits 最大绝对误差 | — | `0.0` | 正确性通过 |
| 8 请求 × 32 token 的物理 KV 容量 | `2.0 MiB` | `0.5 MiB` | `-75%` |
| Pool utilization | `12.5%` | `50.0%` | `4.0x` |
| 已分配容量的 reservation efficiency | `12.5%` | `100%` | 短请求无整槽预留 |
| TTFT P50 | `2.909 ms` | `3.384 ms` | Paged 慢 `16.3%` |
| TPOT P50 | `2.657 ms` | `2.875 ms` | Paged 慢 `8.2%` |
| Release/Reuse | 通过 | 通过 | 生命周期通过 |
| OOM 原子回滚 | 不适用 | 通过 | 无长度变化、无 Block 泄漏 |

这是一项 **Runtime 容量管理优化**，不是当前版本的延迟优化。Paged 后端用较小的共享
Block Pool 换取更高的有效容量利用率，同时保留可审计的连续 K/V materialization；因此
它仍有 8% 左右的 Decode 开销。这个限制被保留在报告中，不把显存收益误写成速度收益。

## 2. 为什么选择这个优化方向

### 2.1 原 Fixed Slot 的容量模型

Fixed Slot 的 K/V 张量为：

```text
[num_layers, max_batch_size, num_kv_heads, max_sequence_length, head_dim]
```

一个请求只要 lease 一个 slot，就独占 `max_sequence_length` 个 token 的容量。其静态
容量和物理字节数分别为：

```text
capacity_tokens = max_batch_size × max_sequence_length

KV_bytes = 2 × num_layers × capacity_tokens
           × num_kv_heads × head_dim × dtype_bytes
```

当在线请求大多较短、长度差异很大时，未使用的 slot 尾部不能借给其他请求。实测工作负载
为 `max_batch_size=8`、`max_sequence_length=256`、8 个请求各使用 32 token：

```text
真实使用 = 8 × 32  = 256 token
Fixed 预留 = 8 × 256 = 2048 token
有效利用率 = 256 / 2048 = 12.5%
```

这不是某个 CUDA Kernel 慢，而是资源所有权模型导致的结构性浪费。

### 2.2 用什么指标作出判断

本阶段没有用“路线表排到了”作为唯一理由，而是使用以下指标和依赖关系：

1. `used_tokens / total_capacity_tokens`：Pool 的真实利用率；
2. `used_tokens / allocated_capacity_tokens`：Block 内部碎片造成的预留效率；
3. `physical_bytes`：运行时实际预分配 K/V 张量字节数；
4. OOM 前后 `lengths` 与 `allocated_blocks` 是否不变；
5. release 后 Block 和 request id 是否可复用；
6. Fixed/Paged logits 是否对齐；
7. TTFT/TPOT 是否出现不可接受的回归；
8. Scheduler、Continuous Batching 是否已有可管理、可回收的 Request 级 KV 状态。

Fixed Slot 在第 1、2、3 和第 8 项都无法满足后续 Runtime 主线，因此先做 Paged KV，
再做 Scheduler，依赖顺序是合理的。

## 3. 目标、非目标与配置取舍

### 本阶段目标

- 先建立正确、可测试、可回滚的 Paged KV 数据结构；
- Model 不感知固定或分页物理布局；
- Fixed Slot 保留为数值 Oracle 和性能基线；
- 允许 `max_batch_size × max_sequence_length` 的理论最大容量大于物理 Pool；
- 显存不足必须失败得明确，而且不能泄漏资源。

### 本阶段非目标

- 不实现 mixed-length attention；
- 不实现 Scheduler、Admission Control 或抢占；
- 不实现直接消费 BlockTable 的 Paged Attention CUDA Kernel；
- 不宣称 Paged 后端比连续内存延迟更低；
- 不提前加入 Prefix Cache、KV Offload 或多 GPU。

Paged 配置只要求 Pool 至少容纳一个 `max_sequence_length` 请求，而不要求同时容纳所有
`max_batch_size` 请求的最坏长度。这是有意的 overcommit：提高常见短请求容量利用率，
代价是下一阶段必须由 Admission Control 根据空闲 Block 决定是否接纳请求。

## 4. 架构设计

```mermaid
flowchart LR
    R["RequestKVState"] --> T["BlockTable<br/>logical block → physical block"]
    T --> A["BlockAllocator<br/>allocate / free / reuse"]
    A --> P["KVBlockPool<br/>L × blocks × Hkv × block_size × D"]
    M["NanoInferModel"] --> B["KVCacheBackend"]
    B --> F["Fixed KVCacheStorage"]
    B --> G["PagedKVCacheStorage"]
    G --> R
    G --> P
```

### 4.1 `KVBlockPool`

物理布局为：

```text
[num_layers, num_blocks, num_kv_heads, block_size, head_dim]
```

同一个请求的一个 token block 在所有 Transformer 层使用相同的物理 block id。这样一张
BlockTable 就能描述全模型的 KV 所有权，避免每层维护独立分配状态。

### 4.2 `BlockAllocator`

- `allocate(n)` 在空闲 Block 不足时先失败，不做部分分配；
- `free(ids)` 检查越界、重复释放和未分配 Block；
- 释放后排序，测试和复现时优先复用最小 block id；
- 记录 allocated/free block 数，为 Scheduler 和 Metrics 提供容量依据。

### 4.3 `BlockTable`

每个请求维护逻辑 block 到物理 block 的映射。逻辑 token 位置的寻址公式为：

```text
logical_block = token_position // block_size
block_offset  = token_position % block_size
physical_block = block_table[logical_block]
```

### 4.4 `RequestKVState`

状态包括：

- `request_id`：当前仍沿用 Executor 的 slot id 接口；
- `length`：已经提交、对读取者可见的逻辑长度；
- `block_table`：当前拥有的物理 Block；
- `pending`：一次尚未提交的 append 事务。

这使不同请求可以分别拥有不同长度；当前 Model 的批处理入口仍要求等长，mixed-length
执行留给 M5 Continuous Batching。

## 5. Append 的事务原理

模型的每次 Prefill/Decode 会经过全部 Transformer 层。假设第 3 层失败，如果第 1、2 层
已经增加逻辑长度，读取者会看到不完整的 KV。因此采用 stage/commit/abort：

```mermaid
sequenceDiagram
    participant Model
    participant Cache
    participant Allocator
    participant Pool
    Model->>Cache: stage layer 0, expected_start=T
    Cache->>Allocator: 一次性申请本批次所需新 Block
    Allocator-->>Cache: block ids 或原子 OOM
    Cache->>Pool: 写入 layer 0 K/V
    Model->>Cache: stage layer 1 ... layer N-1
    alt 所有层成功
        Model->>Cache: commit_append
        Cache->>Cache: length = T + append_length
    else 任意层异常
        Model->>Cache: abort_append
        Cache->>Allocator: 释放本事务新增 Block
        Cache->>Cache: length 保持 T
    end
```

写入已有的最后一个半满 Block 也可能发生在 commit 前。失败后这些物理字节不会被逻辑
读取，并会在下一次 retry 时覆盖；新申请的 Block 则立即归还 Allocator。

## 6. 实施与优化步骤

### Step 1：统一缓存后端

增加 `KVCacheBackend` 和统一的 `stage_rotated_layer / commit_append /
abort_append / metrics` 契约。Attention 不再直接取得 Fixed Slot 的 layer storage，
Executor 通过 `RuntimeConfig.cache_backend` 选择 `fixed` 或 `paged`。

### Step 2：实现四个 Paged KV 核心对象

依次完成 BlockPool、Allocator、BlockTable 和 RequestKVState，并先用独立单测验证寻址、
跨块、重复释放、确定性复用和原子 OOM。

### Step 3：接入 Prefill/Decode

Paged 后端先应用 RoPE，再把 rotated K 和 V 写入物理 Block；Attention 前将逻辑 KV 前缀
materialize 成现有 SDPA 可消费的连续张量。这样无需同时修改 Attention 数学，降低了
架构重构和数值错误叠加的风险。

### Step 4：加入模型级异常回滚

`forward_with_cache` 将多层执行和 commit 包在异常边界中。通过人为注入第二层异常，验证
长度仍为 0、已分配 Block 回到 0。

### Step 5：第一版性能测量

v1 使用逐 token Python 循环写 Block。正确性和容量均通过，但 RTX 5060 结果为：

| v1 指标 | Fixed | Paged v1 | Paged / Fixed |
|---|---:|---:|---:|
| TTFT P50 | `2.938 ms` | `9.026 ms` | `3.07x` |
| TPOT P50 | `2.681 ms` | `2.872 ms` | `1.071x` |

这个结果说明 Prefill 的瓶颈不是分页思想本身，而是每 token 触发一次 Python 索引和小
`copy_`，造成大量细粒度 CUDA launch。

### Step 6：按 Block 边界向量化写入

v2 将写入循环从“每 token 一次”改为“每个连续 Block 片段一次”：

1. 计算当前物理 Block 与 offset；
2. 计算到本 Block 末尾或 append 末尾的连续长度；
3. 对整段 `[Hkv, chunk, D]` 执行一次 `copy_`；
4. 继续下一个 Block。

最终 TTFT 从 `9.026 ms` 降到 `3.384 ms`，相对 Paged v1 降低约 `62.5%`；相对
Fixed 的差距由 `207%` 收窄为 `16.3%`。TPOT 仍约慢 `8.2%`，主要来自每层把多个
Block gather/concat 为连续 Attention 输入。

## 7. 最终验证结果

### 7.1 正确性与故障测试

- CPU Fixed/Paged 跨 Block Prefill + Decode logits 对齐；
- RTX 5060 FP16 Fixed/Paged logits 最大绝对误差 `0.0`；
- Allocator OOM 不发生部分分配；
- Paged OOM 后 request lengths 和 allocated blocks 均不变化；
- 模型中间层异常后 pending Block 全部释放；
- Release 后 Block id 与 request id 可确定性复用；
- MHA/GQA 既有全量回归未破坏。
- 普通与 `CUDA_LAUNCH_BLOCKING=1` 全量结果均为 `106 passed, 13 subtests passed`。

### 7.2 容量指标解释

最终容量场景：4 层、Hkv=2、D=32、FP16、8 个活动请求、每个 32 token。

| 指标 | Fixed | Paged |
|---|---:|---:|
| Pool token capacity | 2048 | 512 |
| 已分配 token capacity | 2048 | 256 |
| 实际 used tokens | 256 | 256 |
| 空闲、可再分配 tokens | 0 | 256 |
| 物理字节 | 2,097,152 | 524,288 |
| Pool utilization | 0.125 | 0.500 |
| Reservation efficiency | 0.125 | 1.000 |

`reservation_efficiency=1.0` 是因为本场景 32 token 正好是两个 16-token Block，不代表
所有长度都没有内部碎片。一般情况下，单请求最多浪费 `block_size - 1` 个 token；后续
Benchmark 会加入 mixed-length 分布来观察真实碎片。

### 7.3 可复现命令

```bash
cd /home/asus/CUDA/CUDA1/cuda-llm-kernels/NanoInfer

PYTHONPATH=src \
/home/asus/CUDA/CUDA1/cuda-llm-kernels/.venv/bin/python \
  -m pytest tests/test_paged_cache.py -q

/home/asus/CUDA/CUDA1/cuda-llm-kernels/.venv/bin/python \
  scripts/run_paged_kv_validation.py \
  --device cuda:0 \
  --dtype float16 \
  --warmup 2 \
  --repeats 20 \
  --output artifacts/m3_paged_kv/paged_kv_rtx5060_fp16_v2.json
```

结构化证据：

- `artifacts/m3_paged_kv/paged_kv_rtx5060_fp16.json`：逐 token 写入 v1；
- `artifacts/m3_paged_kv/paged_kv_rtx5060_fp16_v2.json`：Block chunk 写入最终版。

## 8. 当前限制与为什么暂时保留

1. **Paged Attention 尚未实现**：当前仍 materialize 连续 K/V，因此 TPOT 慢约 8%。
   这是清晰的优化债务，但 Scheduler/Continuous Batching 先决定真正的 batch 和 BlockTable
   访问模式；现在写 CUDA Kernel 容易围绕错误接口优化。
2. **Cached batch 仍要求等长**：RequestKVState 已能表达不同长度，但 Model 尚不能在同一
   iteration 消费 mixed length；由 M5 解决。
3. **Allocator 尚非线程安全**：M4 引入单一调度所有者后再确定并发边界。
4. **没有 Admission Control**：Paged Pool 允许 overcommit，当前 OOM 会安全失败，但尚未
   提前排队；M4 将用 free blocks、token budget 和 batch budget 做接纳判断。
5. **没有抢占或 KV Offload**：不属于主体框架当前门禁。

## 9. 下一步

下一工程里程碑是 **M4 Request Scheduler**，不是立即编写 Paged Attention Kernel。

执行顺序：

1. 定义完整 Request 数据结构和状态机；
2. 建立 Waiting Queue / Running Queue；
3. 实现 FCFS；
4. 同时检查 `max_batch_size`、`max_num_tokens` 和可用 KV Blocks；
5. 实现 Token Budget 与 Admission Control；
6. 确保 FINISHED/CANCELLED/TIMEOUT/FAILED 都释放 RequestKVState 和 Block；
7. 记录 queue latency、waiting/running 数、KV utilization；
8. 用故障注入验证任何终态都不泄漏资源。

Paged Attention/Gather 融合会在 Scheduler 和 Continuous Batching 的执行形状稳定后，
通过 Profile 决定是否进入 CUDA Graph 前的专项优化。

## 10. 后续学习时应掌握的核心问题

工程完成不等于个人已经掌握。后续教学将按既定流程进行：完整运行链路 → 功能模块 →
优化证据 → 全部讲完后检测 → 根据回答纠错 → 面试标准模板。

学习时需要能独立回答：

1. Fixed Slot 为什么在短请求场景浪费容量？
2. Pool utilization 与 reservation efficiency 有什么区别？
3. BlockTable 如何把逻辑 token 定位到物理 KV？
4. 为什么 Block 分配要按 append 事务一次性完成？
5. 为什么写入物理 KV 后不能立即增加逻辑 length？
6. OOM、层异常和 release 分别如何保证不泄漏？
7. 为什么 Paged KV 能提高容量利用率，却可能降低单请求 TPOT？
8. 为什么当前先做 Scheduler，而不是马上写 Paged Attention CUDA Kernel？
