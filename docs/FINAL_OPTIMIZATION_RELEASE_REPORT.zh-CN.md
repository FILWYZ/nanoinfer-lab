# NanoInfer 最终优化工程候选版报告

## 1. 最终范围

本报告定义的“最终”是当前可验证合同内的工程收口：单 RTX 5060、Qwen2.5-0.5B/Qwen3-0.6B、
BF16/FP16、单 worker、最大上下文 128 的 OpenAI-compatible 推理服务。它不代表通用大模型
生产引擎已经超过 vLLM，也不包含分布式、数千 token context 或 INT4 精度验收。

## 2. 最终默认配置

- HF config/safetensors/tokenizer + Qwen/Llama Adapter；
- GQA/MQA、BF16、Greedy/Temperature/Top-K/Top-P/Repetition/EOS/Stop；
- Paged KV、FCFS、Continuous Batching、Ragged context-bucket Decode；
- B1/B2/B4/B8/B16 × context CUDA Graph auto；
- Prefill last-token-only Final Norm/LM Head；
- Exact Prefix KV LRU 512 token + one-hit admission filter；
- Chunked Prefill `None`、Adaptive context merge 关闭、Graph 内 Argmax 关闭；
- OpenAI API/SSE、治理、Prometheus/Grafana、在线 Benchmark、Docker/Compose/CI。

## 3. 为什么保留这些优化

| 优化 | 判断证据 | 结果 | 决策 |
|---|---|---|---|
| Ragged Paged Decode | exact grouping 每轮串行多个 group | Decode groups `-56.6%`，吞吐 `+56.2%`，TPOT P95 `-63.8%` | 默认保留 |
| Prefill last logits | 全 prompt vocab logits 随长度线性浪费 | P128 transient memory `-33.29 MB/-82.7%`，logits diff 0 | 默认保留 |
| Exact Prefix Cache | 固定 4 prompt 重复出现 | TTFT P95 `-70.5%`，E2E P95 `-58.7%` | 512 token + 二次准入 |
| Adaptive bucket merge | Ragged 后仍有 1.79 group/iteration | TPOT P95 `+61.3%` | 默认关闭 |
| Graph 内 Argmax | Graph 外仍有一次 reduction launch | 吞吐 `-0.5%`，显存 `+24.4 MB` | 默认关闭 |
| Chunked Prefill C32 | 计划项，需验证短上下文公平性 | P40-P64 吞吐 `-18.4%`、TTFT P95 `+397%` | 默认关闭 |

## 4. 最终 RTX 5060 四档结果

Qwen2.5-0.5B BF16、20 measured + 4 warmup/rate、4 固定 prompt、O16、Greedy、EOS off、
B16/C128、Prefix 512、Ragged Graph：

| 输入速率 | Request throughput | Token throughput | TTFT P95 | TPOT P95 | E2E P95 | Queue P95 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 req/s | 1.04 req/s | 16.72 tok/s | 33.83 ms | 9.35 ms | 147.91 ms | 2.90 ms |
| 5 req/s | 5.13 req/s | 82.06 tok/s | 6.55 ms | 7.39 ms | 101.49 ms | 3.36 ms |
| 10 req/s | 10.03 req/s | 160.43 tok/s | 0.84 ms | 6.47 ms | 94.04 ms | 0.32 ms |
| 20 req/s | 18.09 req/s | 289.39 tok/s | 20.83 ms | 12.99 ms | 204.11 ms | 0.72 ms |

低命中门禁使用 40 个唯一 prompt、0 warmup：one-hit filter 产生 40 miss/40 rejection、0 entry、
0 cached token；cache off/on 吞吐为 248.92/249.29 tok/s。说明默认策略不会让一次性 prompt
污染 KV pool。过载尾延迟只用于 off/on 同合同检查，不与重复 prompt 主结果横向比较。

## 5. 为什么现在停止继续“优化”

- Paged KV pool 与 CUDA Graph buffer 已预分配，Decode 没有 `cudaMalloc` 热点，
  `cudaMallocAsync`/Memory Pool 缺少指标依据；
- 0.5B BF16 模型和 4096-token KV 容量没有 OOM/容量压力，INT4/FP8 KV 的精度风险高于当前收益；
- Graph 内 Argmax 已证明只有 capture 没有真实 fusion 不会加速；真正 fused LM Head kernel 需要
  独立 CUDA/CUTLASS 项目和质量门禁；
- C128 下 Chunked Prefill 已负收益，数千 token 前不应默认开启；
- 当前最主要的通用差距需要专用 Paged Attention/CUTLASS/Triton 学习与更大模型合同，不应在
  现有小模型结果上虚报完成。

因此当前版本已经达到“由 Profile 证明的最优保留集合”，继续堆功能会降低可审计性。

## 6. 最终验证与未关闭门禁

代码最终门禁：Ruff、普通 pytest、`CUDA_LAUNCH_BLOCKING=1`、真实 Qwen 在线基准和资源
释放。历史 Compute Sanitizer 为 21/21、0 errors。

仍有两个不能由当前会话擅自关闭的外部门禁：

1. WSL 没有 Docker Engine/Compose 且无免密 sudo，所以 live 三容器启动未实测；
2. 真实 SSE client disconnect cleanup 测试按约定必须得到用户单独授权，目前仍排除。

除这两项外，工程代码、测试、RTX Artifact 和中文优化报告已收口。教学应按
“完整运行→模块原理→保留/拒绝优化→检测→纠错→面试模板”统一回顾。
