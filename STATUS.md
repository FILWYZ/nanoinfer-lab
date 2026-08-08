# NanoInfer 当前状态

更新日期：2026-08-09

## 结论

NanoInfer 已形成当前验证合同内的最终工程候选版：单 RTX 5060、Qwen2.5-0.5B / Qwen3-0.6B、
BF16/FP16、C128、单 worker。M0-M10 主体、M11 部署实现、M12 Profile 驱动优化均已完成
代码、测试、服务器 Artifact 和中文报告；尚有两个外部门禁未关闭。

## 里程碑

| 里程碑 | 工程状态 | 说明 |
|---|---|---|
| M0-M2 Runtime/HF/Qwen | 已通过 | Strict Loader、GQA/MQA、BF16、Sampling、两款 Qwen Oracle |
| M3 Paged KV | 已通过 | Pool/Allocator/BlockTable、事务、OOM 回滚、容量指标 |
| M4 Scheduler | 已通过 | FCFS、六状态、Batch/Token/KV Admission、终态释放 |
| M5 Continuous Batching | 已通过 | 动态加入退出、混合 Prefill/Decode、即时回收 |
| M6 CUDA Graph | 已通过 | Batch×Context Bucket、静态 Paged Decode、Dispatcher |
| M7 Serving | 已通过 | OpenAI completions/chat/models、SSE、health、metrics |
| M8 请求治理 | 五类故障通过 | 真实 SSE disconnect cleanup 待用户单独授权 |
| M9 Observability | 已通过 | Prometheus、Grafana 9 面板、请求 timeline、GPU/KV 指标 |
| M10 Online Benchmark | 已通过 | 1/5/10/20 req/s、Transformers/vLLM、公平合同与报告 |
| M11 部署工程 | 实现/静态契约通过 | Docker live Compose 受 WSL 无 daemon 阻塞 |
| M12 高级优化 | 已收口 | Ragged Decode、Prefill 显存、Exact Prefix Cache 保留；三项负实验关闭 |

## 最终保留集合

- Ragged context-bucket Paged Decode：Decode groups `-56.6%`、Token throughput `+56.2%`；
- Prefill last-token-only projection：P128 transient memory `-82.7%`，logits diff `0`；
- Exact Prefix KV LRU + one-hit filter：重复 prompt TTFT P95 `-70.5%`、E2E P95 `-58.7%`；
- 40 个唯一 prompt：40 miss/40 rejection、0 entry/0 cached token，避免 one-hit 污染；
- Adaptive context merge、Graph 内 Argmax、C32 Chunked Prefill 因端到端负收益默认关闭。

## 最终 RTX 5060 门禁

- Ruff：通过；
- Deployment contracts：`5/5`；
- 普通 pytest：`172 passed, 1 deselected, 13 subtests`；
- `CUDA_LAUNCH_BLOCKING=1`：`172 passed, 1 deselected, 13 subtests`；
- 最终 20 req/s 重复 prompt：`18.09 req/s`、`289.39 tok/s`、TTFT P95 `20.83 ms`、
  TPOT P95 `12.99 ms`、E2E P95 `204.11 ms`；
- 历史 Compute Sanitizer：21/21，0 errors。

## 未关闭外部门禁

1. `test_stream_generator_close_cancels_disconnected_client` 按约定仍排除，必须得到用户单独授权；
2. WSL 没有 Docker Engine/Compose 且无免密 sudo，live 三容器启动未实测。

这两项不影响代码收口，但在关闭前不能表述为“所有生产门禁 100% 通过”。

## 教学状态

工程阶段已收口，个人掌握尚未检测，统一教学已经开始。两个外部门禁作为项目边界保留，
不再阻止已验证模块的知识回顾。教学顺序：

1. 完整运行链路；
2. Runtime/Loader/Model；
3. Paged KV/Scheduler/Continuous Batching；
4. CUDA Graph/Ragged Decode；
5. Serving/Governance/Observability/Deployment；
6. 保留优化与负实验；
7. 测试、纠错、面试标准回答模板；
8. 最后更新简历。

## 入口

- `docs/FINAL_OPTIMIZATION_RELEASE_REPORT.zh-CN.md`
- `docs/FINAL_UNIFIED_TEACHING_GUIDE.zh-CN.md`
- `docs/ROADMAP.md`
- `docs/LEARNING_PLAN.md`
- `artifacts/final_release/final_repeated_qwen25_rtx5060_v2.json`
- `docs/M12_RAGGED_PAGED_DECODE_OPTIMIZATION_REPORT.zh-CN.md`
- `docs/M12_PREFILL_LAST_LOGITS_OPTIMIZATION_REPORT.zh-CN.md`
- `docs/M12_PREFIX_CACHE_OPTIMIZATION_REPORT.zh-CN.md`
