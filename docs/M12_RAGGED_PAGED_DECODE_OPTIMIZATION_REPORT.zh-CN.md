# M12.1 Ragged Paged Decode 优化报告

## 1. 为什么选择这个方向

M10 的 Qwen2.5-0.5B BF16 在线 Profile 显示：20 req/s 时 CUDA Graph 没有 fallback，
单个 Decode group P95 也只有约 6 ms，但一轮要按完全相同的 KV logical length 拆成多个
group 串行执行。旧实现每轮平均约 5.67 个 Decode group，TPOT P95 却达到约 154 ms。
因此瓶颈不是 Graph capture 数量不足，也不是单个 GEMM，而是合批维度过严。

## 2. 优化原理

静态 Decode Core 本来就接受逐行 `position_ids`，attention visible mask 也是逐行生成。
Paged KV 的每个请求拥有独立 BlockTable，所以不同 logical length 的行可以共享同一个
`[batch bucket, context bucket]` Graph：

1. 每行在自己的 `position_id` 写入新 K/V；
2. 每行只看 `key_position <= position_id` 的前缀；
3. BlockTable 把逻辑块映射到互不冲突的物理块；
4. Context bucket 之外的填充位置虽参与静态形状计算，但被 visible mask 隔离。

这把分组键从 `exact logical length` 放宽为 `nearest context bucket`，减少 Graph replay 次数，
同时保持 Graph-friendly 静态 Tensor shape。

## 3. 实现步骤

### 3.1 异长事务

Paged KV 新增逐请求 `expected_starts` 的 prepare/commit/abort。所有行需要的新 Block 先一次性
分配；任一校验、Graph replay 或提交失败时，所有新增 Block 一起回滚。逻辑长度只在每层
K/V 都写完后发布。

### 3.2 Ragged Dispatcher

Dispatcher 读取每行 cache length，以最大 `length + 1` 选择 context bucket，把真实 lengths
复制到静态 `position_ids`，并用异长事务提交。若不存在可容纳的静态 bucket，异长请求不会
静默走非原子的逐行 fallback，而是显式失败。

### 3.3 Continuous Batching

存在 Dispatcher 时，Decode 请求按 context bucket 合并，并按最大 batch bucket 切块；没有
Dispatcher 或 A/B 选择 `exact` 时仍保留旧行为。每个 ExecutionGroup 记录完整
`cache_lengths_before`，方便审计真正的异长合批。

### 3.4 可观测性与 A/B

Metrics 新增每阶段 prefill/decode group 计数。在线 Benchmark 新增
`--decode-grouping exact|ragged`，保证两条路径除分组算法外使用完全相同合同。

## 4. 正确性结果

- CPU Static：异长 `(2, 4)` 合批 logits 与两个独立 Reference Decode 对齐；
- RTX 5060 CUDA Graph：异长行真实 Graph replay 与 Reference 对齐；
- 故障注入：跨 Block boundary 的所有行恢复原 logical length 和 allocated block 数；
- 普通与 `CUDA_LAUNCH_BLOCKING=1`：均为 `160 passed, 1 deselected, 13 subtests`；
- 被排除项仍只有待单独授权的真实 SSE disconnect cleanup 门禁。

## 5. RTX 5060 在线 A/B

合同：Qwen2.5-0.5B、BF16、20 req/s、40 measured + 8 warmup、4 个固定 prompt、
每请求固定生成 16 token、Greedy、EOS disabled、B16/C128、CUDA Graph auto。

下表使用反转顺序后的 v2 复测结果：

| 指标 | Exact length | Ragged bucket | 变化 |
|---|---:|---:|---:|
| Decode groups | 422 | 183 | `-56.6%` |
| Request throughput | 12.02 req/s | 18.77 req/s | `+56.2%` |
| Token throughput | 192.29 tok/s | 300.30 tok/s | `+56.2%` |
| TTFT P95 | 895.10 ms | 69.34 ms | `-92.3%` |
| TPOT P95 | 101.32 ms | 36.71 ms | `-63.8%` |
| E2E P95 | 1706.26 ms | 486.77 ms | `-71.5%` |
| Queue P95 | 773.08 ms | 0.76 ms | `-99.9%` |

第一轮 exact→ragged 也得到 193.53→299.72 tok/s 和 420→183 Decode groups，说明收益
不是运行顺序偶然造成。Ragged 在这一合同下已接近 20 req/s 输入速率，因此排队延迟从
过载状态回到接近零；该结果不能外推到任意模型、上下文或更高请求率。

## 6. 代价与边界

- Ragged 会计算到同 bucket 最大 context，长度分布极散时会增加无效 attention 工作；
- v2 进程末 GPU allocated 从约 1.92 GB 增到 2.06 GB，主要来自 8 个而非 6 个 Graph capture；
- 当前仍是静态 Paged gather + SDPA，不是 FlashInfer/vLLM 的专用 Paged Attention kernel；
- Prefill 仍按 exact prompt length 分组，长 prompt 会重复走整段 prefill；
- 本次提升来自消除串行 group，不等同于单个 kernel 变快。

## 7. 是否保留与下一步

正确性、故障原子性和两轮端到端 A/B 均通过，Ragged Paged Decode 作为默认路径保留，
`exact` 仅作为回归基线。下一步重新 Profile Ragged 后的剩余瓶颈：优先判断 Chunked Prefill
能否降低长 prompt 的阻塞与 TTFT；Prefix Cache 必须先证明 workload 存在重复前缀，量化
则在建立显存/带宽收益合同后再做，不按愿望清单盲目实现。
