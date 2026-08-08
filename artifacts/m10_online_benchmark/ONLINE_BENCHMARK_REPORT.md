# NanoInfer M10 Online Benchmark Report

所有后端已通过同一 prompt token、输出长度、greedy 和 deterministic open-loop 合同检查。

## 原始结果

### nanoinfer

| Req/s | Req throughput | Tok throughput | TTFT P95 ms | TPOT P95 ms | E2E P95 ms | Fail |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.04 | 16.70 | 41.10 | 9.10 | 170.17 | 0 |
| 5 | 5.11 | 81.72 | 26.73 | 6.44 | 118.36 | 0 |
| 10 | 9.02 | 144.25 | 60.68 | 45.47 | 514.18 | 0 |
| 20 | 9.36 | 149.71 | 500.58 | 154.09 | 1520.47 | 0 |

### transformers-eager-serial

| Req/s | Req throughput | Tok throughput | TTFT P95 ms | TPOT P95 ms | E2E P95 ms | Fail |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.04 | 16.65 | 36.22 | 25.35 | 262.86 | 0 |
| 5 | 4.98 | 79.74 | 59.84 | 12.95 | 247.24 | 0 |
| 10 | 5.19 | 82.97 | 1690.97 | 12.53 | 1869.18 | 0 |
| 20 | 5.19 | 82.99 | 2590.58 | 12.69 | 2768.86 | 0 |

### nanoinfer-openai

| Req/s | Req throughput | Tok throughput | TTFT P95 ms | TPOT P95 ms | E2E P95 ms | Fail |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.04 | 16.71 | 37.10 | 9.14 | 151.95 | 0 |
| 5 | 5.10 | 81.62 | 33.63 | 6.60 | 128.08 | 0 |
| 10 | 8.87 | 141.90 | 69.07 | 47.23 | 580.95 | 0 |
| 20 | 9.14 | 146.31 | 544.52 | 157.25 | 1564.50 | 0 |

### vllm-openai

| Req/s | Req throughput | Tok throughput | TTFT P95 ms | TPOT P95 ms | E2E P95 ms | Fail |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.05 | 16.79 | 11.24 | 6.14 | 99.65 | 0 |
| 5 | 5.18 | 82.86 | 9.73 | 3.75 | 61.38 | 0 |
| 10 | 10.20 | 163.21 | 8.90 | 3.75 | 60.90 | 0 |
| 20 | 19.75 | 316.03 | 13.32 | 3.84 | 65.41 | 0 |

## 公平对比

### NanoInfer / Transformers（in-process）

比值小于 1 的 latency 更好；比值大于 1 的 throughput 更好。

| Req/s | Req throughput ratio | Tok throughput ratio | TTFT P95 ratio | TPOT P95 ratio | E2E P95 ratio |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.00x | 1.00x | 1.13x | 0.36x | 0.65x |
| 5 | 1.02x | 1.02x | 0.45x | 0.50x | 0.48x |
| 10 | 1.74x | 1.74x | 0.04x | 3.63x | 0.28x |
| 20 | 1.80x | 1.80x | 0.19x | 12.14x | 0.55x |

### NanoInfer / vLLM（OpenAI HTTP/SSE）

比值小于 1 的 latency 更好；比值大于 1 的 throughput 更好。

| Req/s | Req throughput ratio | Tok throughput ratio | TTFT P95 ratio | TPOT P95 ratio | E2E P95 ratio |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.00x | 1.00x | 3.30x | 1.49x | 1.52x |
| 5 | 0.99x | 0.99x | 3.45x | 1.76x | 2.09x |
| 10 | 0.87x | 0.87x | 7.76x | 12.59x | 9.54x |
| 20 | 0.46x | 0.46x | 40.89x | 40.93x | 23.92x |
