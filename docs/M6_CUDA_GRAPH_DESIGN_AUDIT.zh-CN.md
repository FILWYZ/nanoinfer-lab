# NanoInfer M6：CUDA Graph 设计审计与实施门禁

更新日期：2026-08-08  
状态：**Graph-safety 审计历史文档；M6 工程已完成**

> 实施更新：M6 已完成，最终实现与结果见
> [M6 CUDA Graph 优化报告](./M6_CUDA_GRAPH_OPTIMIZATION_REPORT.zh-CN.md)。实现没有永久
> 预留 scratch block，而是采用零初始化 KV Pool + inactive lane 零 delta scatter，在不减少
> Scheduler 可用 KV 容量的前提下通过 padding 隔离门禁。

## 1. 为什么不能直接 Capture 当前 Decode

CUDA Graph replay 要求被捕获操作的 shape 和内存地址稳定，capture 内不能依赖新的动态
分配。PyTorch 官方文档也要求静态输入 shape、稳定输入/输出 Buffer；
`torch.compile(mode="reduce-overhead")` 只在满足 CUDA-only、可捕获等条件时使用 CUDA
Graph，且并不保证所有模型都能降低开销。

当前 NanoInfer Decode 存在：

| 动态项 | 当前实现 | 直接 Capture 的问题 |
|---|---|---|
| Batch size | Continuous Engine 每轮变化 | Graph shape 不一致 |
| Cache length | `common_length()` 返回 Python int | replay 会固化 capture 时长度 |
| Attention K/V length | 只 gather 当前 logical prefix | SDPA shape 每步增长 |
| Paged Block 数 | 跨 block 时动态 allocate | capture 中出现动态资源变化 |
| K/V materialization | 每层 Python list + `torch.cat` | Tensor 地址和 cat 数量变化 |
| Cache commit | Python 更新 Request length | replay 不会自动执行 Python 状态更新 |
| Bucket padding | 尚无 inactive lane | 向上取 Bucket 会污染真实 KV |

如果忽略这些问题，Graph 可能成功 replay，但始终读取旧 prefix 或覆盖旧 KV position。这类
结果可能很快，却不是正确的自回归 Decode，因此必须先重构数据面。

## 2. 为什么只有 Batch Bucket 不够

原计划只有 B1/B2/B4/B8/B16。Batch shape 虽然稳定，但 Attention 的 key length 仍会从
P、P+1、P+2…增长。

正确方案有两个：

1. 所有 Graph 固定读取 `max_sequence_length`，用 mask 隐藏未来 token；shape 最简单，
   但短上下文浪费大量显存带宽和 Attention 计算；
2. 使用 `Batch Bucket × Context Bucket`，例如：

```text
Batch:   B1, B2, B4, B8, B16
Context: T16, T32, T64, T128, T256, T512
```

实际 `(B=3,T=73)` 映射到 `(B4,T128)`，并用 active mask 与 key-valid mask 保持语义。
NanoInfer 选择第二种，避免所有短请求都按 Tmax 计算。

## 3. 计划中的静态 Graph Buffer

每个 `(B_bucket,T_bucket)` Graph 实例预分配：

- `input_token_ids[B_bucket,1]`；
- `position_ids[B_bucket]`；
- `active_mask[B_bucket]`；
- `block_table[B_bucket,max_blocks_in_T_bucket]`；
- 静态 logits/output token Buffer；
- padding lane 使用的独立 scratch KV Block。

模型权重和全局 `KVBlockPool` 地址固定。每次 replay 前只把本轮 token、position、BlockTable
和 active mask copy 到静态输入 Buffer。

## 4. Paged KV 需要新增的 Graph 事务

Graph replay 只负责 GPU Tensor 操作，Request 长度与 Block 所有权仍由 CPU 控制面管理：

```text
prepare_graph_append
  → 为即将写入的 token 原子准备 Block
  → 生成固定 shape BlockTable Tensor
  → replay CUDA Graph
  → commit_graph_append 更新 logical length
```

replay/copy 失败时执行 `abort_graph_append`，释放本次新增 Block，保持 M3 的事务不变量。

Graph 内部不能再用 Python `torch.cat` gather。需要使用静态 BlockTable Tensor 一次性
gather Bucket 范围内的 K/V，并通过 mask 忽略超出 logical length 的位置。

## 5. Dispatcher

Dispatcher 输入实际 group size 与最大 logical context：

1. 选择不小于实际 B 的最小 Batch Bucket；
2. 选择不小于 `context+1` 的最小 Context Bucket；
3. 填充 active rows；
4. padding rows 指向 scratch block，不写真实 Request KV；
5. replay；
6. 只读取 active rows 输出；
7. commit active Request lengths。

不存在合适 Bucket、设备不是 CUDA、dtype/backend 不支持或 capture 失败时，必须显式回退
Eager Decode，并记录 fallback reason。

## 6. 完成门禁

M6 只有同时满足以下条件才标记完成：

1. B1/B2/B4/B8/B16 Dispatcher 映射测试；
2. 至少覆盖两个 Context Bucket；
3. Eager/Graph 多步 logits 与生成 token 对齐；
4. 每次 replay 后 cache logical length 正确递增；
5. 跨 KV Block 边界仍正确；
6. Bucket padding 不改变 active rows，且不污染真实 Block；
7. Graph 失败后 pending Block 无泄漏；
8. Continuous Engine 可选择 Eager/Graph；
9. 记录 capture time、Graph memory、replay count 和 fallback count；
10. RTX 5060 比较 Eager/Graph TPOT、CPU launch overhead 与 Mixed Workload E2E；
11. 没有端到端收益时保留 Eager 默认，并如实记录负结果。

## 7. 为什么不直接依赖 `torch.compile(reduce-overhead)`

`reduce-overhead` 可利用 CUDA Graph 降低 Python/launch overhead，但官方文档明确说明收益
不是保证的，并受输入 mutation、Graph break 和可捕获性限制。NanoInfer 可以将它作为
A/B 候选，但不能用它替代：

- 明确的 Bucket 路由；
- Paged KV BlockTable 静态化；
- Request length 的事务提交；
- replay/fallback 可观测指标；
- 多步自回归正确性 Oracle。

## 8. 下一实现顺序

1. Paged Cache `prepare/commit/abort graph append`；
2. Tensorized static BlockTable gather/write reference；
3. Eager static-shape Decode Oracle；
4. Batch×Context Bucket Dispatcher；
5. CUDA Graph capture/replay；
6. Continuous Engine 可选接入；
7. RTX 5060 数值、状态和性能 A/B；
8. 完整 M6 优化报告。

官方依据：

- PyTorch `CUDAGraph`：https://docs.pytorch.org/docs/stable/generated/torch.cuda.graphs.CUDAGraph.html
- PyTorch `torch.compile`：https://docs.pytorch.org/docs/stable/generated/torch.compile.html
- PyTorch CUDA Graph API：https://docs.pytorch.org/docs/cuda.html
