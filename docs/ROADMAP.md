# NanoInfer 可执行 Roadmap

更新日期：2026-08-08

这份 Roadmap 将长期愿望拆成有依赖关系的工程里程碑。每一阶段只有在代码、测试、
实测证据和教学验收都完成后才标记完成；“接口存在”不等于“模型可运行”。

## 当前基线

`M0` 已完成：严格 MiniMind 权重加载、Full-Prefix、Prefill、单 token Decode、固定
Slot KV Cache、Greedy Generation、FP16 CUDA 融合算子和 RTX 5060 性能证据。

当前工程检查点：`M1/M2/M3/M4/M5/M6/M7/M9/M10` 已通过；`M8` 实现与五类故障矩阵
已通过，但 SSE client-disconnect cleanup 仍待授权复跑。`M11` 代码、静态契约、CI 与
RTX 5060 环境 Artifact 已通过，live Compose 因 WSL 缺少 Docker daemon 保留外部门禁。
M12 Profile 驱动优化已收口：Ragged Paged Decode、Prefill last-logits 和 Exact Prefix Cache
保留；Adaptive merge、Graph Argmax 内收、短上下文 Chunked Prefill 因负收益关闭默认。
INT4/FP8/Memory Pool 在当前 0.5B/C128 Profile 下没有容量或分配热点证据，转为未来扩展。
当前为最终工程候选版，剩余两个外部门禁是 Docker live Compose 和待授权 SSE disconnect。
外部门禁关闭后再统一进行模块教学、检测、纠错和面试模板。

## 主线里程碑

| ID | 工程里程碑 | 完成门禁 | 状态 |
|---|---|---|---|
| M1 | HF Config、safetensors、tokenizer、Llama/Qwen Adapter | Qwen2.5-0.5B 与 Qwen3-0.6B 本地资产可加载；与 Transformers Full-Prefix/Cached logits 对齐 | 已通过 |
| M2 | GQA/MQA、显式 head_dim、Q/K Norm、BF16、Sampling | MHA/GQA/MQA 单测；两款 Qwen 实测；Temperature/Top-K/Top-P/Repetition/EOS/Stop 可复现 | 已通过 |
| M3 | Paged KV Cache | KVBlockPool、Allocator、BlockTable、Request KV 状态的 allocate/append/free/reuse 全部通过故障测试 | 工程已通过；待教学验收 |
| M4 | Request Scheduler | WAITING/RUNNING/终态；FCFS、Token Budget、Batch/Token/KV 三重容量约束和资源释放 | 工程已通过；统一教学待后续 |
| M5 | Continuous Batching | mixed length、动态加入/退出、Prefill/Decode 混合、完成即回收；吞吐与排队基准 | Grouped 版本工程已通过；统一教学待后续 |
| M6 | CUDA Graph | B1/B2/B4/B8/B16 × Context Bucket；Dispatcher；Eager/Graph 的 Launch、TPOT/Mixed E2E A/B | 工程已通过；统一教学待后续 |
| M7 | OpenAI Serving | `/v1/chat/completions`、`/v1/completions`、`/v1/models`、health、metrics、SSE；Runner/API 解耦 | 工程已通过；统一教学待后续 |
| M8 | 生产级请求管理 | Cancellation、Timeout、Admission、Backpressure、Queue Limit、OOM、断连、优雅退出和异常回收 | 实现与五类故障矩阵通过；SSE 断连门禁待复跑 |
| M9 | Observability | Prometheus 覆盖请求、延迟、吞吐、Batch、KV、GPU；Grafana Dashboard；指标一致性测试 | 工程已通过；统一教学待后续 |
| M10 | Online Benchmark | 1/5/10/20 req/s；TTFT/TPOT/E2E P50/P95/P99；NanoInfer/PyTorch/vLLM 同负载报告 | 工程已通过；统一教学待后续 |
| M11 | 部署工程 | Docker/Compose 一键启动 NanoInfer、Prometheus、Grafana；CPU/CUDA 分层 CI | 实现/静态契约通过；live Compose 待 Docker 宿主机 |
| M12 | 高级 Runtime/CUDA | Prefix Cache、Chunked Prefill、INT8/INT4、融合 Sampling、FP8 KV、Memory Pool；按 Profile 决策 | Ragged Decode、Prefill 显存、Exact Prefix Cache 通过；另三项负实验已留档 |
| M13 | GPU 编程与框架对照 | Triton/CUTLASS/CuTe 基准；对照 vLLM/SGLang/TRT-LLM；至少一个小型 upstream PR | 未开始 |

## 为什么调整了原顺序

真实 Qwen 接入不是单纯文件 I/O：Qwen2.5-0.5B 使用 GQA 和 QKV bias，
Qwen3-0.6B 还使用显式 `head_dim` 与 Q/K Norm。因此 M1 与 M2 有一段必要重叠：

1. 先忠实解析 HF 元数据、发现 safetensors 分片、接入 tokenizer；
2. 再让模型结构表达 GQA、bias、显式 head dimension、Q/K Norm 和 HF RoPE；
3. 然后严格转换权重，并与 Transformers 做端到端数值对齐；
4. 真实 logits 稳定后再扩展 Sampling；
5. 之后才重构 Paged KV，避免在错误模型语义上构建 Scheduler。

CUDA Graph 放在 Continuous Batching 后，因为 Graph Bucket 依赖稳定的批次形状、Buffer
所有权和 Decode 热路径；在线 Benchmark 放在 Serving 与 Metrics 后，才能测到 TTFT、
Queue Latency 和真实请求吞吐。

## 核心主体完成线

```text
HF/Qwen 可执行
  → Sampling
  → Paged KV
  → Scheduler
  → Continuous Batching
  → CUDA Graph
  → OpenAI API + Streaming
  → 请求治理
  → Prometheus + Grafana
```

完成到这里，NanoInfer 才具备“单 GPU 推理服务 Runtime 主体框架”。量化、Prefix
Cache、Chunked Prefill、CUTLASS/Triton、分布式及 RAG/Agent 都是后续增强，不阻塞
主体成型。

## 每个里程碑的统一验收

每个 M 阶段必须同时提供：

1. 功能代码与异常路径；
2. 自包含单元测试和服务器 CUDA/集成测试；
3. 可复现命令、环境信息、JSON/日志 Artifact；
4. 正确性 Oracle 或不变量；
5. 性能优化阶段必须有公平 A/B，不以微基准替代端到端结果；
6. 文档更新，并明确已完成、未完成和当前限制；
7. 学习检测、纠错完成后，个人掌握状态才可标记完成。

## 可选扩展

主体完成后再选一条主攻方向：CUDA（FP8/FP4、W4A16、CuTe）、推理引擎
（Prefix Cache、Preemption、KV Offload、Speculative Decoding）、AI Infra
（Multi-worker、Router、Kubernetes、PD Disaggregation）或应用工作负载
（RAG、Agent、MCP、Tool Calling）。应用层放在 Serving 之上，不反向污染 Engine。
