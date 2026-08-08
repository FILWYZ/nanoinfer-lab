# M12.6 Exact Prefix KV Cache 优化报告

## 1. 为什么选择该方向

M10/M12 在线合同固定循环 4 个 prompt，重复前缀明确存在。Ragged Decode 后 20 req/s 已接近
饱和，Prefill 仍为每个请求重复计算相同 prompt。Prefix Cache 因此具备真实 workload 信号，
而不是从路线清单盲选。

## 2. 方案与资源模型

实现容量受限的 exact-prompt LRU KV Cache：

1. Prompt 完成 Prefill 后缓存首 token 与 KV 前缀；
2. 完整 KV block 由 BlockAllocator 引用计数共享，cache 与每个 request 分别持有 ownership；
3. 最后一个 partial block 不共享可写物理块，而是缓存紧凑 tail tensor，命中时复制到请求
   私有 block，避免后续 Decode 写坏其他请求的共享前缀；
4. LRU eviction/clear 释放 cache ownership，request terminal 释放 request ownership；
5. restore 失败时回滚 retain、tail allocation 和 BlockTable；
6. `capacity_tokens` 限制逻辑缓存规模，完整共享 block 计入 Paged allocator 容量，tail bytes
   单独暴露；
7. Prometheus 增加 entries/cached tokens/tail bytes 与 hit/miss/eviction 指标；
8. Manager shutdown 主动 clear，保证进程内复用和关停释放边界明确。

这是 exact-prefix cache，不是 SGLang Radix Cache：当前不做 token trie、任意最长前缀匹配、
跨 worker 共享或 host offload。

## 3. 正确性与故障门禁

- Allocator retain/free 只在 refcount 归零时回收物理 block；
- 完整 block 命中保持相同 physical id，原请求释放后 cache ownership 仍有效；
- partial tail 恢复后所有层 K/V 与源请求逐元素一致；
- 重复 prompt 不执行第二次 Model Prefill，生成首 token 与首次请求一致；
- clear 后 allocated blocks 回到 0；
- 普通与 `CUDA_LAUNCH_BLOCKING=1` 均为
  `172 passed, 1 deselected, 13 subtests`。

## 4. RTX 5060 在线 A/B

合同：Qwen2.5-0.5B BF16、20 req/s、40 measured + 8 warmup、4 个循环 prompt、O16、
B16/C128、Ragged CUDA Graph。Cache 容量 128 token，实际 4 entries/26 cached tokens；
全程 44 hit/4 cold miss、0 eviction，measured 阶段开始前 warmup 已建立 4 个 entry。

反转顺序 v2：

| 指标 | Cache off | Cache on | 变化 |
|---|---:|---:|---:|
| Token throughput | 299.68 tok/s | 304.47 tok/s | `+1.6%` |
| Request throughput | 18.73 req/s | 19.03 req/s | `+1.6%` |
| TTFT P95 | 78.75 ms | 23.21 ms | `-70.5%` |
| TPOT P95 | 58.04 ms | 12.81 ms | `-77.9%` |
| E2E P95 | 697.55 ms | 288.32 ms | `-58.7%` |

首轮 off→on 同样得到 299.30→304.13 tok/s、TTFT P95 63.03→24.09 ms、E2E P95
489.82→263.71 ms，收益方向稳定。TPOT 改善来自减少 Prefill 与 Decode 的迭代竞争，不能解释
为单个 Decode kernel 更快。

## 5. 决策与限制

默认 Serving 容量设为 512 token，并加入 one-hit filter：prompt 首次出现只记录哈希，第二次
完成后才缓存 KV，避免唯一流量复制 tail/占用 block。在线 Benchmark 默认仍为 0，要求 A/B
显式开启。收益严格依赖重复 prompt。最终 40 个唯一 prompt 门禁中，cache-on 为 40 miss、
40 single-hit rejection、0 entry、0 cached token、0 eviction；吞吐 248.92→249.29 tok/s，未出现
物理缓存污染或显著吞吐回归。当前 exact match 对 system prompt
完全相同的 Chat/RAG 场景有效，但不复用“相同 system prompt + 不同 user suffix”。

下一次升级应在数千 token context workload 下实现 block-aligned longest-prefix trie，并对照
vLLM Prefix Cache/SGLang Radix Cache；在当前 C128 项目中继续扩展 Radix 结构缺少收益证据。
