# M12.3 Prefill Last-Token Logits 优化报告

## 原因与指标

生成只需要 Prefill 最后一个位置的 logits，旧路径却对 `[B, prompt_length, hidden]` 全部位置
执行最终 RMSNorm 和 `LM Head [hidden, vocab]`。这会产生与 prompt length 成正比、随后立即
丢弃的 logits。优化门禁同时检查 logits 正确性、Prefill P50/P95 和峰值瞬时显存，避免只用
理论 FLOPs 判断。

## 方案与原理

`forward_with_cache` 新增显式 `last_token_only` 合同。在所有 Transformer layer 完成且 K/V
已写入后，仅切出最后一行 hidden/pending residual，再执行最终 Add+RMSNorm 和 LM Head。
不能在更早层裁剪，因为 Prefill causal attention 仍需要为所有 prompt token 生成逐层 K/V。

ReferenceExecutor 保留默认 full-logits 语义用于 Oracle；Continuous Engine 的生成路径默认
启用 last-token-only。在线 Benchmark 可通过 `--prefill-logits full|last` 做公平 A/B。

## RTX 5060 结果

Qwen2.5-0.5B BF16、B1、5 warmup + 30 measured、full/last 逐次交替：

| Prompt | Full P50 | Last P50 | Speedup | Full transient | Last transient | 节省 |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 24.05 ms | 24.15 ms | 1.00x | 20.14 MB | 3.49 MB | 16.65 MB |
| 128 | 27.03 ms | 26.87 ms | 1.01x | 40.27 MB | 6.98 MB | 33.29 MB |

两档 `last_logits_max_abs_diff = 0`。短 prompt 在线 O16 合同中吞吐也处于噪声范围：
299.72 vs 299.80 tok/s。因此本项不宣称显著加速；保留理由是 P128 峰值瞬时显存下降约
82.7%，且不损害正确性或稳定性能。

## 结果与下一步

普通和 `CUDA_LAUNCH_BLOCKING=1` 回归均为
`163 passed, 1 deselected, 13 subtests`。下一步针对 Decode：当前 Graph 输出完整 vocab logits，
Continuous Engine 随后在 Graph 外单独 launch argmax。将 Greedy 专用 LM Head→Argmax 纳入
Graph，比较 launch、Graph memory、TPOT 和端到端吞吐；Sampling 路径仍必须保留 logits。
