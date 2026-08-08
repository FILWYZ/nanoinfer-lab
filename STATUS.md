# NanoInfer 当前状态

更新日期：2026-08-08

## 工程进度

| 里程碑 | 状态 | 核心证据 |
|---|---|---|
| M0 基线 Runtime/CUDA | 已通过 | Fixed KV、Cached Decode、4 类融合算子、RTX 5060 性能报告 |
| M1 HF/Qwen 接入 | 已通过 | Qwen2.5-0.5B / Qwen3-0.6B Transformers Oracle |
| M2 GQA/BF16/Sampling | 已通过 | MHA/GQA/MQA、Q/K Norm、BF16 和 Sampling 测试 |
| M3 Paged KV Cache | 工程已通过；待教学验收 | Fixed/Paged 对齐、Block 生命周期、OOM 回滚、容量/延迟 Artifact |
| M4 Request Scheduler | 下一工程阶段 | 尚未开始 |

## M3 最终结果

Paged KV 已实现 `KVBlockPool → BlockAllocator → BlockTable → RequestKVState`，支持
Request 级 allocate、append、free、reuse、跨块读写和事务式 abort。

RTX 5060、FP16、4 层/Hkv2/D32、`max_batch=8`、`max_sequence=256`、8 个请求各 32
token 的实测：

- Fixed/Paged Prefill + Decode logits 最大绝对误差：`0.0`；
- 物理 KV Pool：`2.0 MiB → 0.5 MiB`，减少 `75%`；
- Pool utilization：`12.5% → 50.0%`；
- Reservation efficiency：`12.5% → 100%`；
- v1 逐 token 写入改为 v2 Block chunk 后，Paged TTFT P50：
  `9.026 ms → 3.384 ms`，降低约 `62.5%`；
- 最终 Paged 相对 Fixed：TTFT 慢 `16.3%`，TPOT 慢 `8.2%`；该开销来自连续 KV
  materialization，未虚标为延迟优化；
- OOM 回滚、模型中间层异常回滚、Block/request id 释放复用全部通过；
- 普通和 `CUDA_LAUNCH_BLOCKING=1`：均为 `106 passed, 13 subtests passed`；
- Ruff 静态检查通过。

## 工程状态与学习状态

M3 的代码、测试、服务器实测与技术文档已经完成；个人掌握状态尚未检测，因此只标记
“工程已通过”，不标记“已掌握”。后续教学仍遵守：完整知识讲解 → 统一检测 → 根据回答
纠错 → 面试标准回答模板。

## 下一步

下一工程阶段为 M4 Request Scheduler：

1. Request 数据结构与 WAITING/RUNNING/终态状态机；
2. Waiting Queue / Running Queue 与 FCFS；
3. `max_batch_size`、`max_num_tokens`、KV free blocks 三重约束；
4. Token Budget 与 Admission Control；
5. FINISHED/CANCELLED/TIMEOUT/FAILED 的统一资源释放；
6. Queue latency、请求计数和 KV utilization 指标；
7. 故障注入和无资源泄漏门禁。

## 证据入口

- `docs/M3_PAGED_KV_OPTIMIZATION_REPORT.zh-CN.md`
- `artifacts/m3_paged_kv/paged_kv_rtx5060_fp16.json`
- `artifacts/m3_paged_kv/paged_kv_rtx5060_fp16_v2.json`
- `tests/test_paged_cache.py`
- `scripts/run_paged_kv_validation.py`
- `docs/ROADMAP.md`
- `docs/LEARNING_PLAN.md`
