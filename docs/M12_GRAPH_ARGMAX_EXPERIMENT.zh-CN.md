# M12.4 CUDA Graph 内 Argmax 负结果实验

## 假设与方案

旧 Greedy Decode 的 CUDA Graph 输出完整 vocab logits，Graph replay 返回后再单独执行
`argmax`。实验新增 `decode_token_ids`：把 LM Head 后的 argmax 也捕获到静态 Graph，只返回
token id；原 logits 路径继续用于 Sampling 和 A/B。

这只是 Graph 内收，不是 fused LM Head+Argmax kernel。LM Head 仍先物化完整 logits，随后
执行独立 reduction，只是少了一次 Graph 外 launch。

## RTX 5060 A/B

Qwen2.5-0.5B BF16、20 req/s、40+8 请求、O16、Ragged grouping：

| 指标 | Logits + Graph 外 Argmax | Graph 内 Argmax | 变化 |
|---|---:|---:|---:|
| Token throughput | 300.58 tok/s | 299.09 tok/s | `-0.5%` |
| TPOT P95 | 37.70 ms | 37.92 ms | `+0.6%` |
| E2E P95 | 503.48 ms | 490.51 ms | `-2.6%` |
| Decode groups | 181 | 181 | 不变 |
| GPU allocated | 2.028 GB | 2.053 GB | `+24.4 MB` |

## 结论

吞吐和 TPOT 没有改善，显存还因新增 captured output/workspace 增加，因此不设为默认。
实现与 `--decode-output argmax` 留作正确性和未来 fused kernel 对照，生产默认仍为 logits。

若未来 Profile 证明 LM Head/Argmax 成为主瓶颈，应实现分块 vocab GEMV + online max reduction，
直接输出 token id，真正避免完整 logits 的全局内存写入；不能把“捕获两个 kernel”称作融合。
