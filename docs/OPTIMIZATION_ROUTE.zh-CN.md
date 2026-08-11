# NanoInfer Lab 优化技术路线

本文只记录“为什么做、如何验证、结果如何、为什么进入下一步”。完整数字和复现参数见各阶段
报告与 `artifacts/`。

## 1. M0：单请求基线

基线已具备 Full-Prefix、Prefill、Decode、固定 Slot KV 和 FP16 CUDA 算子。早期 Profile 将
Cached TPOT P50 从 `7.200 ms` 降到 `1.467 ms`，但它仍是固定模型、固定 Slot、无在线调度的
单请求 Runtime。

下一步原因：如果模型数学和真实权重尚未对齐，继续构建 Scheduler/Serving 会放大错误，因此
先接入 HF/Qwen 和 Transformers Oracle。

## 2. M1/M2：HF/Qwen、GQA/MQA、BF16、Sampling

Qwen2.5 和 Qwen3 分别包含 GQA、QKV Bias、显式 Head Dim、Q/K Norm 和不同 RoPE 语义。项目
增加 HF Config/Tokenizer/Safetensors、模型 Adapter、Canonical Weight Names 和事务式 Strict
Loader，并以 Transformers、内部 Full-Prefix 和 Cached 路径三层对齐。

结果：两款真实模型可加载，FP32 下一 Token Logits 最大误差约 `2.4e-5`，BF16/FP32 Greedy
Argmax一致。

下一步原因：真实模型正确后，固定 Slot 在短请求场景中暴露容量浪费。

## 3. M3：Paged KV Cache

8 个请求各使用 32 Token、Slot 最大 256 时，Fixed Slot 只使用预留容量的 `12.5%`。项目实现
Block Pool、Allocator、BlockTable、Request KV State 以及 Prepare/Commit/Abort事务。

结果：同合同物理 KV 从 `2.0 MiB` 降到 `0.5 MiB`，Pool Utilization从 `12.5%` 提升到
`50%`；Paged单请求 TPOT约慢 `8.2%`，因此准确定位为容量优化而非延迟优化。

下一步原因：Paged Overcommit需要请求级 Admission，防止运行中途容量不足。

## 4. M4：Request Scheduler

增加六状态、Waiting/Running Queue、FCFS、Batch/Token/KV三重 Admission、最坏长度 KV
Reservation和统一终态释放。

结果：200轮×8请求的 Schedule P50为 `7.618 μs`、P95为 `11.086 μs`；容量不足可在模型执行
前阻塞，异常后资源归零。

下一步原因：控制面只有微秒级，毫秒级瓶颈在 GPU 请求仍逐个执行。

## 5. M5：Continuous Batching

每个 Decode Iteration动态接纳、退出并重组 Batch，先用 Exact Length Grouping建立可验证基线。

结果：8×P16/O8 Uniform吞吐提升 `4.76×`；Mixed Length仅提升 `1.32×`。差距说明 Exact
Grouping产生多个小 Group和重复 Launch。

下一步原因：先用 CUDA Graph摊薄重复 Launch，再根据在线 Profile判断是否需要 Ragged。

## 6. M6：CUDA Graph

Decode每 Token重复提交相同 Kernel序列。因为 Batch和 Context都动态变化，项目使用
`Batch Bucket × Context Bucket`、静态 Buffer、Lazy Capture和 Graph外 Paged KV事务。

结果：合成 Decode Graph TPOT相对动态 Reference提升 `6.12×–10.89×`，Mixed E2E P50提升
`2.943×`。Capture有时间和显存成本，因此不预捕获完整笛卡尔积。

下一步原因：Runtime热路径成型后，必须接入真实异步客户端验证在线闭环。

## 7. M7/M8：Serving 与请求治理

实现 OpenAI-compatible API、SSE、AsyncRequestManager和单锁 ModelRunner；随后加入 Cancellation、
Timeout、Queue Limit、Backpressure、Failure Cleanup和 Graceful Shutdown。

结果：真实 Qwen/RTX 5060 API闭环通过；Cancel、Timeout、Queue Full、Decode Failure和 Shutdown
五类故障后 active、allocated blocks、used tokens和 reservation均归零。

下一步原因：服务能运行和失败，但还不能解释慢在 Queue、Prefill还是 Decode。

## 8. M9/M10：Observability 与 Online Benchmark

增加 TTFT/TPOT/E2E/Queue/Prefill/Decode Histogram、Request/Token/Batch/KV/GPU/Graph指标，以及
1/5/10/20 req/s deterministic open-loop benchmark。

历史 M10在20 req/s下：NanoInfer HTTP/SSE为 `146.31 tok/s`，vLLM为 `316.03 tok/s`。Profile
同时显示 Graph Fallback为0、单 Decode Group P95约6 ms，但每轮平均有5.67个 Group。

下一步原因：瓶颈不是单 Kernel或 Graph覆盖，而是 Exact Length导致异长请求串行分组。

## 9. M12.1：Ragged Context-bucket Decode

将分组键从 Exact Length放宽为 Context Bucket；每行保留独立 Position、BlockTable、Mask和
Expected Start，并扩展异长 KV事务。

结果：Decode Groups `422→183`（`-56.6%`），Token Throughput `+56.2%`，TPOT P95
`-63.8%`。收益来自减少串行 Group/Graph Replay，不是单个 Attention Kernel变快。

## 10. M12.2：Adaptive Context Merge——关闭

假设：继续跨 Context Bucket合并可减少 Replay。结果 Groups再降29%，但更大的 Padding Gather和
Attention使 TPOT P95 `+61.3%`。中间指标变好而端到端变差，因此默认关闭。

## 11. M12.3：Prefill Last-token Projection——保留

生成只使用 Prefill最后位置 Logits，旧路径却对所有 Prompt位置执行 Final Norm和 LM Head。
所有 Transformer Layer仍处理完整 Prompt，仅在最终 Projection前裁出最后位置。

结果：P128瞬时显存减少 `33.29 MB / 82.7%`，Logits Diff为0；延迟在噪声范围，因此只宣称
显存收益。

## 12. M12.4：Graph 内 Argmax——关闭

把 Argmax捕获进 Graph仍先物化完整 Logits，再执行独立 Reduction，不是真正 Fusion。结果吞吐
`-0.5%`、显存 `+24.4 MB`，默认关闭。

## 13. M12.5：Chunked Prefill C32——关闭

在 P40–64/C128合同下，切块让请求跨更多 Iteration占用 Slot和 Reservation。结果吞吐
`-18.4%`、TTFT P95 `+397.1%`。只有数千 Token上下文且 Profile证明长 Prefill阻塞时才应重测。

## 14. M12.6：Exact Prefix KV Cache——保留

Benchmark存在4个重复 Prompt。完整 KV Block通过 Refcount共享；可写 Partial Tail恢复到请求私有
Block；One-hit Filter防止唯一 Prompt污染容量。

结果：重复 Prompt TTFT P95 `-70.5%`、E2E P95 `-58.7%`。40个唯一 Prompt产生0 Entry和0
Cached Token，说明过滤器没有污染 KV Pool。

## 15. 为什么当前收口

- Paged Pool和 Graph Buffer已预分配，无 Decode `cudaMalloc`热点；
- 0.5B/C128合同没有 INT4或 FP8 KV所需的容量压力；
- Graph Argmax和短上下文 Chunked Prefill已实测负收益；
- 下一阶段需要扩大模型/上下文合同，再评估专用 Paged Attention、Triton/CUTLASS Low-M GEMV、
  真正 Fused LM Head+Sampling、长上下文调度和量化。

当前结论是“当前验证合同内的最优默认保留集合”，不是通用生产引擎最优。
