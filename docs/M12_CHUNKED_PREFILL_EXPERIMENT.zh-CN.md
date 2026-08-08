# M12.5 Chunked Prefill 负结果实验

## 目的与实现

Chunked Prefill 将长 prompt 拆成固定 token 块，使 Decode 可以在块间执行，避免一次超长
Prefill 独占 iteration。实现支持非空 Paged KV 上继续追加 prompt、多轮 Prefill 状态、
Prefill/Decode 混合以及最后一块才产生首 token；输出与 one-shot 完全一致。

## A/B 合同

Qwen2.5-0.5B BF16、RTX 5060、20 req/s、40 measured + 8 warmup、O16、B16/C128、
固定 prompt 重复 8 次后长度为 P40/P48/P56/P64，对比 one-shot 与 chunk size 32。

| 指标 | One-shot | Chunk 32 | 变化 |
|---|---:|---:|---:|
| Prefill groups | 40 | 71 | `+77.5%` |
| Decode groups | 155 | 108 | `-30.3%` |
| Token throughput | 294.74 tok/s | 240.50 tok/s | `-18.4%` |
| TTFT P95 | 105.74 ms | 525.64 ms | `+397.1%` |
| TPOT P95 | 41.68 ms | 84.77 ms | `+103.4%` |
| E2E P95 | 600.18 ms | 1211.56 ms | `+101.9%` |
| Queue P95 | 0.80 ms | 388.80 ms | 明显过载 |

## 原理解释

当前最大上下文只有 128，P40–64 的一次 Prefill 已约几十毫秒，拆分节省不了计算，反而让
请求跨更多 iteration 占用 Scheduler slot/KV reservation，并形成更多 `(past, chunk)` 分组。
Decode group 虽减少，但 Admission 受长期 RUNNING 请求阻塞，最终排队和首 token 全面恶化。

## 决策

Chunked Prefill 功能和 `--prefill-chunk-size` 实验参数保留，但生产默认 `None`。只有满足以下
条件才重启优化：上下文扩展到数千 token；Profile 证明单次 Prefill 阻塞 Decode；Scheduler
增加 chunk-level token budget、公平队列和可抢占 slot；再对不同 chunk size 做尾延迟 A/B。

这项结果不计入项目性能提升，也不能在简历中表述为“Chunked Prefill 加速已完成”。可表述为
“实现并基准评估 Chunked Prefill，在短上下文负收益后基于数据关闭默认路径”。
