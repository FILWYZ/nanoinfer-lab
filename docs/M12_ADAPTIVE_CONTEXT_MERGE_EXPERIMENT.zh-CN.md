# M12.2 Adaptive Context Merge 负结果实验

## 假设

Ragged Paged Decode 后仍有 183 个 Decode group / 102 iterations。假设在 padding 代价可控时，
把相邻 context bucket 合并到最大 bucket，可以进一步减少 Graph replay 并改善 TPOT。

## 方案

实现 `adaptive` 分组模式：估算 `merged_bucket × rows` 与各行原 bucket 之和，只有计算膨胀
不超过 1.5 倍时才跨 bucket 合并。旧 `exact` 和已保留的 `context_bucket` 模式继续存在，
三者通过同一在线基准参数切换。

## RTX 5060 结果

同 M12.1 的 Qwen2.5-0.5B BF16、20 req/s、40+8 请求、O16 合同：

| 指标 | Context-bucket Ragged | Adaptive merge | 变化 |
|---|---:|---:|---:|
| Decode groups | 183 | 130 | `-29.0%` |
| Token throughput | 300.30 tok/s | 296.94 tok/s | `-1.1%` |
| TPOT P95 | 36.71 ms | 59.20 ms | `+61.3%` |
| E2E P95 | 486.77 ms | 744.78 ms | `+53.0%` |
| Graph captures | 8 | 10 | `+25.0%` |

## 结论

实验被拒绝作为默认优化。虽然 replay 数减少，但更大的静态 context 让 SDPA gather/attention
处理更多 padding，并增加 Graph bucket 组合与尾延迟。生产默认保持 `context_bucket`；
`adaptive` 仅作为实验开关和后续专用 Paged Attention kernel 的对照，不计入性能提升。

这个负结果进一步说明下一步不能只看 launch 数，需要 Profile Prefill、LM Head 和静态
Paged gather 的 CUDA time，再选择 Chunked Prefill、Sampling fusion 或专用 kernel。
