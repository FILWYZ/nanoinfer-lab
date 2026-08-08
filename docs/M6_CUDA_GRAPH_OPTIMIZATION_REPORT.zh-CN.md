# NanoInfer M6：CUDA Graph 优化报告

更新日期：2026-08-08  
状态：**工程已通过；统一教学、检测、纠错与面试模板待主体优化完成后进行**

## 1. 为什么选择 CUDA Graph

M5 已经通过 Continuous Batching 提高并行度，但 Decode 每步仍由 Python 逐算子提交：

- 每层 QKV、RoPE、KV 写入、Attention、MLP 和 Norm 都产生独立 launch；
- 自回归每生成一个 token 都重复相同的 launch 序列；
- 小模型和小 Batch 的单个 Kernel 很短，CPU 提交开销占比更高；
- Dynamic Batch 和增长中的 KV 长度又不能直接捕获成一个 Graph。

因此 M6 的判断指标不是 GEMM FLOPS，而是：

1. 异步 host submission time；
2. Decode GPU time / TPOT；
3. Continuous Batching mixed workload E2E；
4. Capture 冷启动时间和额外显存；
5. 多步 logits、greedy token、KV logical length 和故障回滚。

设计审计见 [M6 CUDA Graph 设计审计](./M6_CUDA_GRAPH_DESIGN_AUDIT.zh-CN.md)。审计结论是：
只有 B1/B2/B4/B8/B16 不够，Attention 的 Context shape 也会变化，因此必须采用
`Batch Bucket × Context Bucket`。

## 2. 优化方案

### 2.1 Paged KV 外部写事务

Paged Cache 新增：

```text
prepare_external_append
  → external_block_table_tensor
  → CUDA Graph replay / Static Eager
  → commit_external_append

失败：abort_append
```

CPU 控制面在 replay 前完成可能的跨 Block 分配；只有所有层 GPU 写入成功，才发布新的
Request logical length。Replay 或静态执行抛错时，本次新增 Block 会回滚。

### 2.2 Graph-friendly Static Paged Decode

`StaticPagedDecodeCore` 使用固定 shape 输入：

- `input_ids[B_bucket,1]`；
- `position_ids[B_bucket]`；
- `active_mask[B_bucket]`；
- `block_tables[B_bucket,num_blocks(T_bucket)]`。

每层通过 Tensor BlockTable 完成 Paged KV gather，不再执行 Python list + `torch.cat`。
当前 token 的 K/V 使用扁平物理索引写回全局 KV Pool。

### 2.3 Padding 隔离

原审计计划为 padding lane 预留 scratch block。实现阶段选择了更节省容量的方案：

1. Paged KV Pool 在创建时一次性零初始化；
2. 写入使用 `new-old` 的 additive scatter；
3. inactive lane 通过 `torch.where` 产生严格零 delta；
4. padding lane 即使与 active lane 指向同一物理 Block，也只累加零，不占用额外 KV Block。

该设计避免 Scheduler 永久损失一个物理 Block，同时通过 B3→B4、跨 Block 和重复 replay
测试验证隔离性。

### 2.4 Batch × Context Dispatcher

当前默认 Batch Bucket：

```text
B1 / B2 / B4 / B8 / B16
```

Context Bucket 可按 Runtime 容量配置；RTX 5060 基准使用：

```text
T16 / T32 / T64 / T128 / T256
```

实际 `(B,T)` 映射到两个维度上均不小于实际值的最小 Bucket。超出 Bucket、非 CUDA 设备
或自动模式下 capture 失败时保留 Eager fallback，并累计 capture/replay/fallback 指标。

### 2.5 静态地址生命周期

CUDA Graph 记录的不只是输入 Buffer，也包括 RoPE/索引等 Module Buffer 的原始显存地址。
测试曾发现若 Capture 后释放 Core，显存地址被 allocator 复用会造成 index out of bounds。
最终每个 `_CapturedBucket` 都持有自己的 Core、静态输入、输出和 Graph，生命周期完全一致。

### 2.6 Continuous Batching 接入

`ContinuousBatchEngine` 接受可选 `decode_dispatcher`。Prefill 仍走动态 Eager；只有 iteration
级 Decode group 进入 Graph。这样动态加入、退出、完成即释放和 Scheduler 控制面不需要被
捕获，Graph 只优化稳定且高频的 GPU 热路径。

## 3. 正确性结果

环境：PyTorch `2.13.0+cu130`、CUDA `13.0`、RTX 5060、FP16。

| 场景 | Reference vs Graph max abs | Static Eager vs Graph max abs | Greedy token | KV length |
|---|---:|---:|---|---|
| B1，多 Context Bucket | 0.0009765625 | 0 | 完全一致 | 完全一致 |
| B3 → B4 padding | 0.0009765625 | 0 | 完全一致 | 完全一致 |

门禁使用 `atol=5e-3, rtol=5e-3`。还覆盖：

- 多步 replay；
- KV Block 边界；
- padding lane 隔离；
- replay 失败后的 Block 回滚；
- Bucket 外 Eager fallback；
- Continuous Engine 实际接入。

全量回归：

```text
普通模式：129 passed
CUDA_LAUNCH_BLOCKING=1：129 passed
Ruff（本轮文件）：passed
```

## 4. RTX 5060 性能结果

模型：4 层、C256、FFN768、Hq8/Hkv2、Vocab2048；Prompt=128，连续 Decode=32；
使用代表性 synthetic 权重初始化 `std=0.02`、Norm weight=1。Capture 不计入稳态 TPOT。

| Batch | Reference Eager TPOT | CUDA Graph TPOT | Graph vs Reference | Graph submission P50 |
|---:|---:|---:|---:|---:|
| 1 | 3.198 ms | 0.522 ms | 6.12× | 474 μs |
| 2 | 3.464 ms | 0.499 ms | 6.95× | 451 μs |
| 4 | 4.259 ms | 0.537 ms | 7.93× | 499 μs |
| 8 | 5.501 ms | 0.620 ms | 8.87× | 565 μs |
| 16 | 8.017 ms | 0.736 ms | 10.89× | 688 μs |

在完全相同 Tensor shape 的 Static Eager 对照下，Graph 的 TPOT 提升为 `4.68×–6.59×`，
说明收益不只是静态 Paged gather，还来自把大量 Kernel launch 合并为一次 replay。

### Mixed Continuous Batching

8 请求 Prompt：`64/96/128/64/96/128/160/192`，输出长度：`8/7/6/5/8/7/6/5`。

```text
Reference Eager E2E P50：119.999 ms
CUDA Graph E2E P50：       40.774 ms
E2E speedup：               2.943×
生成 token：                完全一致
```

## 5. 成本与边界

- 单个稳态 T256 Graph 的捕获时间约 `10–16 ms`；
- 记录到的 allocator 显存增量约 `67.1 MB/Graph`；该值是进程级增量近似，不是 CUDA
  Driver 的独占内存核算；
- mixed workload 实际捕获 4 个 Bucket：总 capture `41.34 ms`，记录增量约 `167.8 MB`；
- 因此采用 lazy capture，不在启动时预捕获完整笛卡尔积；
- Static Context Bucket 会对无效 future positions 做部分额外计算，Bucket 越粗浪费越大；
- 当前只支持 Paged KV Decode；Fixed KV、Prefill 和 ragged Paged Attention 不进入 Graph；
- Grouped Continuous Batching 仍按相同 logical cache length 分组，不等同于真正 ragged batch；
- `mode="cuda_graph"` 用于严格门禁，capture 失败直接报错；`mode="auto"` 才允许安全回退。

## 6. 为什么结果可信

1. 性能脚本同时保留动态 Reference Eager、Static Eager 和 CUDA Graph 三条线；
2. Correctness 用相同 token 驱动三个独立 Cache，避免错误 token 继续放大；
3. Capture 冷启动从稳态 TPOT 中排除，但 capture time/显存单独报告；
4. Mixed E2E 使用真实 Scheduler + Continuous Engine，不用纯 replay 微基准替代；
5. 原始 JSON 保留全部 P50/P95、replay count、fallback count 和设备版本。

## 7. 复现命令与证据

```bash
PYTHONPATH=NanoInfer/src .venv/bin/python \
  NanoInfer/scripts/run_cuda_graph_validation.py \
  --device cuda:0 --dtype float16 --warmup 3 --steps 32 \
  --output NanoInfer/artifacts/m6_cuda_graph/cuda_graph_rtx5060_fp16_v4.json
```

证据：

- `src/nanoinfer/cuda_graph.py`；
- `tests/test_cuda_graph.py`；
- `scripts/run_cuda_graph_validation.py`；
- `artifacts/m6_cuda_graph/cuda_graph_rtx5060_fp16_v4.json`。

## 8. 下一步

M6 工程完成，下一里程碑是 M7 OpenAI-compatible Serving：

1. Engine/Serving 解耦；
2. Async Request Manager；
3. `/v1/models`、`/v1/completions`、`/v1/chat/completions`；
4. SSE Streaming；
5. `/health` 与基础 `/metrics`；
6. 为 M8 cancellation、timeout、backpressure 和断连清理预留生命周期接口。

