# NanoInfer M5：Continuous Batching 优化工程报告

更新日期：2026-08-08  
工程状态：**Grouped Continuous Batching 已通过 RTX 5060 门禁；统一教学待主体完成后**

## 1. 结论

M5 将 M4 的静态 Running Set 扩展为 iteration 级执行循环，完成：

- 新请求在每个 iteration 动态加入；
- 完成请求动态退出并立即释放 KV Block；
- 不同 prompt/cache length 的请求同时保持 RUNNING；
- Prefill 和 Decode 在同一 iteration 内混合执行；
- 每轮按 phase 与 logical cache length 重新组织真实 Tensor Batch；
- Greedy 输出、EOS/Length 结束和批次异常释放；
- iteration batch size、group size、input/output tokens 等指标；
- Sequential 与 Continuous 使用同权重、同输入、同 Greedy 策略公平 A/B。

RTX 5060 FP16 结果：

| Workload | Sequential E2E P50 | Continuous E2E P50 | Token Throughput | 提升 |
|---|---:|---:|---:|---:|
| Uniform：8×P16/O8 | `189.38 ms` | `39.77 ms` | `337.95 → 1609.09 tok/s` | `4.76×` |
| Mixed length：8 requests | `133.46 ms` | `100.97 ms` | `337.18 → 445.66 tok/s` | `1.32×` |

两种 Workload 的生成 token 与 Sequential 完全一致；结束后 64/64 KV Block 全部空闲。
普通和 `CUDA_LAUNCH_BLOCKING=1` 均为 `124 passed, 13 subtests passed`。

## 2. 为什么选择 Continuous Batching

M4 解决了“哪些请求可以进入 RUNNING”，但请求仍通过单请求接口依次执行。GPU 每次只处理
一个小 Batch，等待中的请求无法利用当前 iteration 的计算机会。

从 M4 的指标可以判断下一瓶颈：

1. Scheduler P50 只有 `7.618 μs`，远低于毫秒级模型执行；
2. KV Admission 已能提前保证容量；
3. Request 状态和资源释放已经稳定；
4. 吞吐的剩余问题不在控制面，而在如何把 Running 请求组成 GPU Batch。

因此 M5 的目标是提高 Batch size 和 Token Throughput，同时保持 Request 生命周期、输出
正确性和异常释放不变。

## 3. 为什么第一版采用按长度分组

现有 Attention/Cache 接口的 batched path 要求同一 Tensor Batch 中所有请求具有相同
logical cache length。直接声称支持任意 ragged batch 会破坏这一不变量。

M5 采用可执行且诚实的过渡方案：

```text
每个 iteration
  ├─ Scheduler 接纳新请求
  ├─ 旧 RUNNING 请求按 cache length 分 Decode Group
  ├─ 新请求按 prompt length 分 Prefill Group
  ├─ 每个 Group 组成真实 Tensor Batch
  ├─ 生成一个 token
  └─ 完成/失败请求立即释放 KV
```

不同长度请求可以同时 RUNNING，但会进入不同执行 Group。这是 Grouped Continuous
Batching，不是 Ragged Paged Attention；报告和 README 均保留这个边界。

## 4. Engine 状态与 iteration

`EngineRequestState` 记录：

- generated token ids；
- 是否完成 Prefill；
- EOS ids；
- finish reason；
- error detail。

每次 `step()` 输出 `IterationResult`：

- 本轮 admission decision；
- Prefill/Decode Groups；
- finished/failed request ids；
- iteration 后的 running/waiting ids；
- processed requests；
- input/output token 数；
- iteration duration。

`EngineSnapshot` 汇总 iteration 数、总输出 token、最大/平均 iteration batch size。

## 5. 动态加入、退出和混合 Phase

示例：

```text
Iteration 1: Prefill(r1)
Iteration 2: Decode(r1) + Prefill(r2), r1 完成并释放
Iteration 3: Decode(r2) + Prefill(r3), r3 长度完成并释放
Iteration 4: Decode(r2), r2 完成并释放
```

这证明新请求不必等待当前所有请求结束，完成请求也不占用后续 iteration 的 slot/KV。

生成语义与既有 Greedy 路径一致：Prefill logits 产生第一个输出 token；后续 Decode 将上一
输出 token 写入 KV 并预测下一个。达到 `max_new_tokens` 或 EOS 后立即进入 FINISHED。

## 6. 异常路径

一个 execution group 的模型执行具有批次事务语义。Prefill/Decode 抛出异常时：

1. Model abort 当前 KV append；
2. Group 内仍为 RUNNING 的请求全部转为 FAILED；
3. Scheduler release slot 和 reservation；
4. Paged Cache 释放已提交 Block；
5. Engine 记录 phase、异常类型与 detail。

故障注入测试验证 grouped Decode 失败后所有请求 FAILED，reserved KV 和 allocated blocks
均为 0。

## 7. 公平 A/B 方法

Sequential 和 Continuous：

- 共享同一个模型权重；
- 使用相同 prompt token；
- 使用相同 output length；
- 都使用 Greedy Argmax；
- 都使用 Paged KV、FP16、SDPA；
- 都排除 tokenizer、网络和 Serving queue；
- 2 次 warmup、20 次 measured repeat；
- 每轮计时前后 CUDA synchronize；
- 比较最终 token 序列，而非只比较吞吐。

## 8. Uniform Workload 结果

8 请求，每个 P16/O8：

- Prefill Group：B8；
- 7 个 Decode Group：全部 B8；
- iteration batch sizes：`8,8,8,8,8,8,8,8`；
- 平均 iteration batch size：`8.0`；
- E2E：`189.38 → 39.77 ms`；
- Request throughput：`42.24 → 201.14 req/s`；
- Token throughput：`337.95 → 1609.09 tok/s`；
- 提升：`4.76×`。

原因是同长度请求始终保持大 Batch，模型 GEMM/Attention 能一次处理 8 行，请求间共享
Kernel launch 与调度开销。

## 9. Mixed Workload 结果

Prompt lengths：`8,12,16,8,12,16,20,24`；output lengths：
`4,5,6,7,8,4,5,6`。

- iteration batch sizes：`8,8,8,8,6,4,2,1`；
- 平均 batch size：`5.625`；
- Prefill 被拆成 B2/B2/B2/B1/B1；
- Decode 又按不同 cache length 拆成多个小 Group；
- E2E：`133.46 → 100.97 ms`；
- Token throughput：`337.18 → 445.66 tok/s`；
- 提升：`1.32×`。

Mixed 提升显著低于 Uniform，不是测试失败，而是下一瓶颈的证据：按长度分组导致小 Batch、
多次 Python dispatch 和 CUDA launch，无法充分合并不同长度请求。

## 10. 验证门禁

新增测试覆盖：

- 相同长度请求形成真实 B2 Prefill/Decode；
- mixed logical length 同时 RUNNING 并动态重组；
- 新请求加入、旧请求退出、Prefill/Decode 混合；
- `max_new_tokens=0` 不执行模型直接完成；
- grouped Decode 故障的批量 FAILED 和 KV 释放；
- Engine batch metrics；
- RTX 5060 FP16 动态加入/退出。

最终：

```text
pytest:                     124 passed, 13 subtests passed
CUDA_LAUNCH_BLOCKING=1:     124 passed, 13 subtests passed
Ruff:                       passed
```

## 11. 可复现命令

```bash
cd /home/asus/CUDA/CUDA1/cuda-llm-kernels/NanoInfer

PYTHONPATH=src \
/home/asus/CUDA/CUDA1/cuda-llm-kernels/.venv/bin/python \
  -m pytest tests/test_continuous_batching.py -q

/home/asus/CUDA/CUDA1/cuda-llm-kernels/.venv/bin/python \
  scripts/run_continuous_batching_validation.py \
  --device cuda:0 \
  --dtype float16 \
  --warmup 2 \
  --repeats 20 \
  --output artifacts/m5_continuous_batching/continuous_batching_rtx5060_fp16_v1.json
```

## 12. 当前限制

1. 不同 cache length 仍拆成多个 Group，尚无 ragged Paged Attention；
2. Prefill/Decode 在同一 iteration 内混合，但不是单个融合 CUDA launch；
3. 只实现 Greedy Engine Loop，完整 Sampling 状态后续接回；
4. M4 仍使用最坏长度 KV Reservation；
5. 没有异步请求入口、优先级和抢占；
6. Benchmark 不包含网络、tokenizer 与到达率模型；
7. 当前收益适用于记录的合成模型和 Workload，不外推为真实 Qwen 在线 Serving 数据。

## 13. 下一步：M6 CUDA Graph

Uniform Workload 已证明大 Batch 的收益，Mixed Workload 暴露大量小 Group/launch。下一步：

1. 将 Decode 热路径改造成 graph-friendly execution；
2. 为 B1/B2/B4/B8/B16 预分配静态 input/output buffer；
3. Capture CUDA Graph Bucket；
4. 将实际 Group 映射到最近 Bucket；
5. 比较 Eager 与 Graph Decode；
6. 测量 CPU launch overhead 和 TPOT；
7. 对 Mixed Workload 重点判断 Graph 是否能降低小 Group launch 成本。

真正的 Ragged Paged Attention 留作后续 Profile 驱动优化：需要修改 Attention 读取契约，
不能与 CUDA Graph 在同一版本同时引入，否则正确性和性能变化难以归因。

## 14. 后续统一教学问题

主体优化完成后，本模块教学需要回答：

1. Continuous Batching 与静态 Batch 的区别；
2. Prefill logits 为什么直接产生第一个 output token；
3. 为什么完成请求可以不把最后一个 token 写入 KV；
4. mixed length 为什么需要分组；
5. Uniform 为什么提升 4.76×，Mixed 为什么只有 1.32×；
6. Grouped batching 与真正 ragged paged attention 的边界；
7. 为什么下一步选择 CUDA Graph，而不是马上重写 Attention Kernel。
