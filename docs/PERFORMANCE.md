# Performance Engineering and Results（M0 历史基线）

> 本文记录单请求 Cached Decode 的早期性能基线。当前在线结果和 Profile 驱动优化请以根目录
> README、M10/M12 报告和 `artifacts/final_release/` 为准。

## 1. Measurement contract

主性能数字来自以下固定环境：

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 |
| Python | 3.12.3 |
| PyTorch | 2.13.0+cu130 |
| PyTorch CUDA | 13.0 |
| nvcc | CUDA 13.3 |
| Architecture | `sm_120` |
| Model | L8/C512/I1408/H8/V6400 |
| Execution | FP16 SDPA |
| Main workload | B1/P128/O32 |
| Input | deterministic synthetic token IDs |

基准不包含 tokenizer、网络、排队或服务调度时间。

- **TTFT**：Prefill/Full-Prefix forward 加第一个 greedy argmax；
- **TPOT**：首 token 后每次 Decode/Full-Prefix iteration 加 argmax；
- **Throughput**：`batch_size × output_tokens / generation wall time`；
- **Peak transient memory**：模型与 Cache 初始化后的单次请求峰值增量。

每次 token iteration 前后执行 CUDA synchronize，测量同步单请求的实际等待时间；
局部 kernel 使用 CUDA Event microbenchmark 和 PyTorch Profiler 补充。

## 2. Initial bottleneck

初始 Cached TPOT P50 为 `7.200 ms`，比 Full-Prefix 的 `6.095 ms` 更慢。8-step
Decode Profile 中主要出现：

| Operator | Calls | Diagnosis |
|---|---:|---|
| `aten::mm` | 264 | small GEMV/GEMM dominates useful math |
| `aten::index_select` | 264 | Cache slot and RoPE lookup overhead |
| `aten::cat` | 256 | history/new K/V assembly |
| `aten::copy_` | 1040 | Cache write and temporary movement |

结论：KV Cache 理论上减少的 FLOPs 被 Python/Dispatcher、小 kernel launch、临时分配
和显存搬运抵消。

## 3. Optimization sequence

| Stage | TPOT P50 | Throughput P50 | Peak transient | Decision |
|---|---:|---:|---:|---|
| Initial Cached | `7.200 ms` | `138.01 tok/s` | `7,209,984 B` | baseline |
| Contiguous-slot zero-copy | `6.843 ms` | `144.48 tok/s` | `6,161,408 B` | retained |
| Direct staging reference | `6.986 ms` | `141.90 tok/s` | `1,967,104 B` | retained as oracle, not speed win |
| Fused RoPE+KV append | `3.783 ms` | `263.13 tok/s` | `1,967,104 B` | retained |
| Slot metadata reuse | `3.410 ms` | `292.26 tok/s` | `1,968,128 B` | retained |
| Trusted internal Decode | `3.353 ms` | `296.21 tok/s` | `1,968,128 B` | retained |
| Position metadata reuse | `1.642 ms` | `599.50 tok/s` | `1,966,080 B` | retained |
| Fused SwiGLU | `1.613 ms` | `610.32 tok/s` | `1,900,544 B` | retained |
| Fused Add+RMSNorm | `1.566 ms` | `626.22 tok/s` | `1,900,544 B` | retained |
| Deferred residual | `1.467 ms` | `669.66 tok/s` | `2,424,832 B` | speed-first default |

不同阶段的绝对值受运行状态影响；单项归因使用同一版本内的配对 A/B。

## 4. Fair paired A/B

| Optimization | Control -> candidate | TPOT change | Throughput change |
|---|---|---:|---:|
| Zero-copy Cache | `7.200 -> 6.843 ms` | `-4.95%` | `+4.69%` |
| Trusted Decode | `3.439 -> 3.353 ms` | about `-2.5%` | about `+3.1%` |
| Fused RMSNorm | `3.411 -> 2.132 ms` | about `-37.5%` | about `+60.8%` |
| Structural SDPA Mask | `2.783 -> 1.675 ms` | about `-39.8%` | about `+66.7%` |
| Position reuse | `1.675 -> 1.642 ms` | about `-2.0%` | about `+2.1%` |
| Fused SwiGLU | `1.679 -> 1.613 ms` | `-3.92%` | `+5.21%` |
| Fused Add+RMSNorm | `1.607 -> 1.566 ms` | `-2.53%` | `+4.10%` |
| Deferred residual | `1.558 -> 1.467 ms` | `-5.83%` | `+6.22%` |

Add+RMSNorm 的首次对照同时关闭了已有 fused RMSNorm，导致收益虚高。该结果被废弃，
开关修正为“普通 Add + fused RMSNorm”后重新测量；公开结论只使用修正后的 A/B。

## 5. Final results

### Main workload

| Metric | Initial Cached | Final Cached | Change |
|---|---:|---:|---:|
| TTFT P50 | `7.419 ms` | `1.837 ms` | about `-75.2%` |
| TPOT P50 | `7.200 ms` | `1.467 ms` | `-79.6%` |
| Throughput P50 | `138.01 tok/s` | `669.66 tok/s` | `+385%` |
| Peak transient | `7,209,984 B` | `2,424,832 B` | `-66.4%` |
| Static allocated | `68,305,920 B` | `68,310,528 B` | essentially unchanged |

Evidence:

- [Initial baseline](../artifacts/day06_performance_baseline/b1_p128_o32_fp16_sdpa_baseline_v1.json)
- [Final repeated run](../artifacts/day07_rmsnorm/b1_p128_o32_deferred_residual_on_v1_repeat20.json)
- [Optimization summary](../artifacts/day07_rmsnorm/optimization_summary.json)

### Shape Sweep

| B | P | Cached TPOT P50 | Throughput P50 | Cached vs Full-Prefix |
|---:|---:|---:|---:|---:|
| 1 | 32 | `1.444 ms` | `686.10 tok/s` | `3.31x` |
| 1 | 128 | `1.499 ms` | `641.05 tok/s` | `3.25x` |
| 1 | 256 | `1.517 ms` | `642.27 tok/s` | `3.16x` |
| 4 | 32 | `1.566 ms` | `2481.73 tok/s` | `3.07x` |
| 4 | 128 | `1.596 ms` | `2429.51 tok/s` | `3.09x` |
| 4 | 256 | `1.574 ms` | `2449.88 tok/s` | `3.65x` |

[Shape Sweep data](../artifacts/day07_final_shape_sweep/shape_sweep_summary.json)

### Final Decode profile

| Hotspot | CUDA self time |
|---|---:|
| GEMV/GEMM | `69.11%` |
| FlashAttention | `17.40%` |
| Add+RMSNorm | `6.97%` |
| RoPE+KV append | `3.26%` |
| SwiGLU | `1.82%` |
| Standalone RMSNorm | `0.44%` |

[Profile summary](../artifacts/day07_rmsnorm/deferred_residual_v1_profile_summary.json)

约 `86.5%` CUDA self time 已集中在供应商 GEMV/GEMM 与 FlashAttention。继续用教学型
手写 kernel 替换成熟实现会进入高风险、低收益区域；下一阶段更合理的方向是量化、
CUDA Graph、真实权重和请求调度。
