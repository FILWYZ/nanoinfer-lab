# NanoInfer 最终统一教学讲义

## 使用方式

这份讲义严格遵守既定学习流程：先把完整项目运行起来，再按功能模块建立基础模型，最后讲
Profile 驱动优化。全部内容讲完后才进入检测；检测后根据个人回答纠错；纠错完成后再生成
面试标准回答模板和修改简历。

当前工程合同：单 RTX 5060、Qwen2.5-0.5B/Qwen3-0.6B、BF16/FP16、单 worker、C128。
所有结论只在对应 Artifact 的模型、硬件、负载和参数范围内成立。

---

# 第一部分：先看完整项目如何运行

## 1. 一条请求的完整链路

```text
HTTP /v1/chat/completions
  → FastAPI 参数与模型校验
  → tokenizer / chat template
  → AsyncRequestManager
  → ModelRunner 线程安全边界
  → FCFSScheduler Admission
  → ContinuousBatchEngine iteration
  → Prefill 或 Ragged Decode group
  → Paged KV / Prefix KV / CUDA Graph
  → Qwen Transformer + LM Head
  → token event
  → tokenizer decode
  → JSON 或 SSE
  → Prometheus timeline/latency/resource metrics
```

入口文件：

- `scripts/serve_openai.py`：命令行与 uvicorn；
- `src/nanoinfer/server.py`：把模型、Executor、Scheduler、Engine、Manager、API 组装起来；
- `src/nanoinfer/api.py`：OpenAI-compatible HTTP/SSE；
- `src/nanoinfer/serving.py`：异步请求生命周期；
- `src/nanoinfer/continuous_batching.py`：每轮真正执行哪些请求。

项目最关键的认识是：它不是“一个能 forward 的模型”，而是从外部请求到 GPU 状态、再到
资源释放的完整 Runtime。模型数学只占其中一层。

## 2. 启动时发生什么

`build_hf_server` 的初始化顺序不能随便颠倒：

1. 读取 HF `config.json`，适配为 NanoInfer `ModelConfig`；
2. 构造 `RuntimeConfig`，检查 batch、sequence、KV capacity、dtype、device；
3. 创建 `NanoInferModel`；
4. 发现单文件或分片 safetensors；
5. Adapter 把外部权重名转换成 canonical names；
6. Strict Loader 事务式校验并加载；
7. 创建 Paged KV Pool 和 Executor；
8. 创建 Scheduler、CUDA Graph Dispatcher、Continuous Engine；
9. 创建 Request Manager、tokenizer 和 FastAPI app。

任何结构、key、shape、dtype 或运行环境错误，都应在服务接收流量前失败。这叫 fail fast，
不是等到第一个请求执行到某层才报错。

## 3. 请求运行时发生什么

Manager 接收请求后只创建 handle 和时间线，不直接调用模型。后台 worker 每轮：

1. 处理 timeout/cancel；
2. Scheduler 从 WAITING 中按 FCFS 尝试接纳；
3. Engine 先执行已有 Decode，再执行 Prefill/Prefix hit；
4. 每个请求最多在一轮产生一个新 token；
5. 发布 token event；
6. FINISHED/FAILED/CANCELLED/TIMEOUT 时统一释放 slot、KV block 和 reservation。

这种结构让 HTTP 并发、请求状态和 GPU 执行解耦。API 不拥有 KV，Manager 不做 Transformer
数学，Engine 不处理 HTTP 文本。

---

# 第二部分：基础 Runtime

## 4. Config Schema 与支持矩阵

`ModelConfig` 描述模型语义，例如 vocab、hidden、layer、Q heads、KV heads、head_dim、RoPE、
QKV bias、Q/K Norm。`RuntimeConfig` 描述本次运行容量和后端，例如 max batch、max sequence、
KV block size、cache capacity、dtype、attention backend。

必须区分三层：

- 结构合法：例如 hidden/head shape 能整除；
- NanoInfer 当前支持：例如 decoder-only、受支持的 RoPE/Qwen 变体；
- 本次运行装得下：例如 C128、4096 KV token、B16。

配置对象不可变的好处是：模型构造后语义不会被某个请求偷偷修改，测试和 Artifact 能准确
记录运行合同。

## 5. Canonical Weight Names 与 Strict Loader

外部 checkpoint 命名属于模型生态，内部 canonical naming 属于 Runtime。Adapter 必须显式
处理：

- Q/K/V 分离权重 → fused QKV；
- gate/up 分离权重 → fused gate_up；
- tied embedding/LM Head；
- Qwen2 QKV bias；
- Qwen3 Q/K Norm；
- 分片 safetensors index。

Strict Loader 的事务语义是“全部合法才修改模型”：先构造候选映射，检查 missing、unexpected、
collision、shape、dtype、tie，再一次性 copy。若中途失败，模型仍保持加载前状态。

不能静默 reshape、猜键名或忽略多余权重，否则一次“加载成功”可能只是把错误 Tensor 放进了
能广播的位置，错误会延迟到生成质量阶段才暴露。

## 6. Qwen、MHA、GQA、MQA

设 Query heads 为 `Hq`，KV heads 为 `Hkv`：

- MHA：`Hq = Hkv`；
- GQA：`1 < Hkv < Hq`；
- MQA：`Hkv = 1`。

Q 的 shape 是 `[B,Hq,T,D]`，K/V 是 `[B,Hkv,T,D]`。Attention 计算前把 K/V 逻辑扩展到
Query head group，但 KV Cache 只存 `Hkv`，所以 GQA 的主要收益之一是按 `Hq/Hkv` 比例减少
KV 显存和带宽。

Qwen2.5-0.5B 使用 GQA、QKV bias；Qwen3-0.6B 还要求显式 head_dim 和 Q/K Norm。真实模型
接入必须由配置和权重 Oracle 驱动，不能拿一个 Tiny Transformer 假设所有模型结构相同。

## 7. RoPE、BF16 与数值 Oracle

RoPE 给 Q/K 注入绝对 position 的旋转相位。half-rotation 与 interleaved rotation 的元素排列
不同，数学形式相近但不能混用权重/实现。Cached Decode 的 position 是“写入前 KV length”，
不是总生成 token 数的随意计数。

BF16 与 FP16 都是 16-bit：FP16 尾数更多但指数范围小，BF16 指数范围接近 FP32，更不容易
overflow。是否可用不仅取决于 GPU 支持，还取决于自定义 kernel 是否有 BF16 fast path；否则
必须明确 fallback，不能把 FP16 kernel 强行解释成 BF16 支持。

正确性 Oracle 分层：

1. Full-Prefix vs Transformers；
2. Prefill/Cached logits vs Full-Prefix；
3. 每步 argmax/token 一致；
4. Fixed vs Paged KV；
5. Eager Static vs CUDA Graph；
6. 失败后资源状态不变量。

## 8. Full-Prefix、Prefill、Decode

Full-Prefix 每生成一个 token 都重新处理整个 `[prompt + generated]`，复杂度和内存访问随序列
增长。Cached 路径分为：

- Prefill：一次处理 prompt，为每层写入 K/V；
- Decode：每轮只输入 `[B,1]` 新 token，读取历史 KV 并追加一个位置。

KV Cache 省掉的是历史 token 的 K/V projection 与层计算，不是消除 attention 对历史 KV 的
读取。Decode 在小 batch 下常成为 memory/launch-bound，而非大 GEMM compute-bound。

---

# 第三部分：KV、调度与动态批处理

## 9. Fixed KV 为什么要重构为 Paged KV

Fixed Slot 为每个 slot 预留 `[max_sequence_length]`，即使请求只有几个 token 也占完整容量。
Paged KV 把物理存储拆成固定 block：

- `KVBlockPool`：所有层共享的物理 K/V Tensor；
- `BlockAllocator`：分配、引用计数、释放物理 block；
- `BlockTable`：request logical block → physical block；
- `RequestKVState`：logical length、BlockTable、pending transaction。

逻辑连续不要求物理连续。Paged 的收益是容量利用率、动态回收和共享能力；代价是 BlockTable、
gather/scatter 和调度复杂度。

## 10. KV Append 为什么必须事务化

一次 Transformer forward 要为所有 layer 写 K/V。如果第 20 层失败，而前 19 层已经把 logical
length 发布，请求状态就会声称所有层都有新 token，下一步读到的是不一致 cache。

所以流程是：

1. prepare：验证 expected start，一次性预留全部新 block；
2. stage：每层写物理 K/V，但 logical readers 仍看旧 length；
3. commit：所有层成功后统一发布新 length；
4. abort：失败时撤销新 block/partial state。

Ragged Decode 把单个 `expected_start` 扩展为逐行 starts，但原子性不变。

## 11. Request 状态机与 Scheduler

请求状态：WAITING、RUNNING、FINISHED、CANCELLED、TIMEOUT、FAILED。终态不可逆，所有终态
都必须走同一释放出口。

FCFS 只规定顺序，不表示“队首一定能运行”。Admission 同时检查：

- `max_batch_size`；
- `max_num_tokens`；
- KV capacity，按 `ceil((prompt + max_new)/block_size)` 做最坏长度 reservation。

Reservation 与真实 used tokens 不同：前者保证将来不会生成一半才 OOM，后者表示已经写入的
logical token。Scheduler 只承诺容量，不执行模型。

## 12. Continuous Batching

静态 batching 要等整批请求全部结束，短请求完成后仍占 batch row。Continuous Batching 每个
Decode iteration 重组 batch：

- 新请求可加入；
- 完成请求立即退出并释放 KV；
- Prefill 与 Decode 可同轮存在；
- mixed sequence length 共存；
- 每轮重新依据 active request 构造 tensor batch。

旧 Grouped 路径按 exact KV length 分组。它在功能上支持 mixed length，却会让一轮串行执行
多个小 group；“支持动态批处理”不代表“动态批处理已经高效”。

---

# 第四部分：CUDA Graph 与 Ragged Decode

## 13. CUDA Graph 解决什么

单 token Decode 包含许多小 kernel。CPU 逐个 launch 会让 TPOT 被 Python/Dispatcher/driver
开销支配。CUDA Graph capture 一次固定执行 DAG，之后 replay，减少 launch overhead。

Graph 要求地址和 shape 稳定，所以 NanoInfer：

- 预分配 input、position、active mask、BlockTable buffer；
- Capture B1/B2/B4/B8/B16；
- Context 使用 16/32/64/128 bucket；
- 实际 batch 向上映射到最近 bucket；
- padding row 由 active mask 隔离；
- capture failure 显式计数并 fallback。

Graph 不会自动让模型计算变少。它优化提交方式，不能把低效 Tensor math 变成高效 kernel。

## 14. Ragged Paged Decode

Static core 原本已经接受逐行 position 和 visible mask，但 Engine 仍按 exact length 分组。M10
Profile 显示 20 req/s 下每轮约 5.67 个 Decode group，单 group 约 6 ms，却造成高 TPOT。

Ragged 优化步骤：

1. KV transaction 接受逐行 expected starts；
2. 每行按自己的 position 写 K/V；
3. 每行用自己的 visible mask 只看合法前缀；
4. 分组键从 exact length 放宽为 nearest context bucket；
5. 保留 batch bucket 静态 shape。

结果：Decode groups `-56.6%`、Token throughput `+56.2%`、TPOT P95 `-63.8%`。收益来自
减少串行 group/Graph replay，不是单个 attention kernel 加速。

## 15. 为什么 Adaptive 跨 bucket 合并失败

进一步把 16/32 等不同 context bucket 合并到最大 bucket，确实让 groups 183→130，但所有短行
必须计算更长的 gather/attention，Graph capture 组合也增加。最终 TPOT P95 `+61.3%`。

工程结论：优化目标是端到端 latency/throughput，不是最小化某一个中间计数。Group 更少只是
解释变量，不能作为保留门槛。

---

# 第五部分：Serving 与生产请求治理

## 16. ModelRunner、Manager 与 API 的职责

- ModelRunner：用锁保护单 Engine 所有权，提供 submit/step/cancel/snapshot；
- AsyncRequestManager：async handle、event queue、worker loop、timeout、shutdown；
- API：协议字段、tokenizer、SSE framing、client disconnect；
- Engine：Tensor 执行和请求输出 token；
- Scheduler：状态与容量。

分层的价值是可测试：Manager 可用 tiny model 测生命周期，API 可用 TestClient 测协议，Engine
可绕过 HTTP 测 GPU 性能。

## 17. Streaming

SSE 每个 token 产生 `data: {...}\n\n`，结束发送 `[DONE]`。Streaming 不等于一次模型调用输出
完整文本后再逐字切分；真实 TTFT 必须在首 token event 到达时记录。

Client disconnect 是资源治理问题：生成器关闭必须 cancel request，随后释放 KV/request state。
当前精确 disconnect 门禁仍等待单独授权，因此不能声称这一项已经实机通过。

## 18. Cancellation、Timeout、Backpressure、Shutdown

- Cancellation：客户端或 API 主动结束；
- Timeout：deadline 到达，状态进入 TIMEOUT；
- Queue Limit：限制 active+waiting，超限立即拒绝；
- Admission：Scheduler 容量不足时 WAITING，不盲目执行；
- Backpressure：入口不能无限堆积 future/event queue；
- Failure：模型异常进入 FAILED；
- Graceful shutdown：停止接收，等待 grace，超时后 cancel 全部。

不论哪条路径，最终不变量都是：无 RUNNING/WAITING 残留、reservation 归零、request-owned KV
释放、handle terminal、错误能返回调用方。

---

# 第六部分：可观测性、Benchmark 与部署

## 19. 指标语义

- TTFT：请求创建到首 token；
- TPOT：相邻输出 token 间隔；
- E2E：请求创建到终态；
- Queue latency：创建到真正 RUNNING；
- Prefill/Decode latency：执行 group 时间；
- Request throughput：完成请求/墙钟时间；
- Token throughput：输出 token/墙钟时间；
- KV utilization：used/physical capacity；
- Reservation efficiency：used/reserved capacity。

P50 描述典型值，P95/P99 描述尾部体验。平均值不能代替尾延迟。Histogram 的 Prometheus
bucket 必须累计，诊断 sample 可以有界，但 counter/sum 不能随 deque 淘汰而丢失。

## 20. 公平 Benchmark

公平比较必须固定：模型与权重、dtype、prompt token ids、输出 token 数、EOS 策略、sampling、
warmup、到达模式、请求数和统计区间。

Open-loop 按目标时间提交，不等上一个请求完成；它能暴露排队和过载。Closed-loop 会把后端慢
自动变成低到达率，掩盖 queue latency。

微基准回答“一个 kernel 为什么快/慢”，端到端 A/B 才决定是否保留优化。Transformers、
NanoInfer、vLLM 比较时还要区分 in-process 与 HTTP/SSE 路径。

## 21. Docker、Compose 与 CI

Dockerfile 使用 CUDA devel/runtime 多阶段：builder 编译 extension wheel，runtime 只带 venv、
CUDA runtime 和启动脚本。模型只读挂载，容器非 root、根文件系统只读。

Compose 拓扑：NanoInfer healthy 后 Prometheus 才抓取；Grafana 自动 provisioning datasource 和
dashboard。CI 分为公共 CPU quality/test 和手工 self-hosted CUDA job，不能在无 GPU Runner 上
把 skip 当成 CUDA 通过。

当前 WSL 无 Docker daemon，所以只完成配置/契约验证；这与 Python/CUDA Serving 已实测是两个
不同门禁。

---

# 第七部分：最终保留优化与负实验

## 22. Prefill Last-Token Logits

生成只需要 prompt 最后位置 logits。所有 Transformer layer 仍必须处理完整 prompt 并写 K/V，
但最后 Add+RMSNorm/LM Head 可以只处理 `hidden[:, -1:]`。

P64/P128 延迟基本持平，却分别减少 16.65/33.29 MB transient memory；P128 约 `-82.7%`。
所以准确表述是“显存优化”，不是“显著吞吐加速”。

## 23. Exact Prefix KV Cache

重复 prompt 首次 Prefill 后可复用 KV 和首 token：

- 完整 block 通过 allocator refcount 共享；
- partial tail 缓存紧凑 Tensor，命中时复制到 request 私有 block；
- one-hit filter 要求第二次出现才准入，避免唯一 prompt 污染；
- LRU eviction 和 shutdown clear 释放 cache ownership。

重复 workload：TTFT P95 `-70.5%`、E2E P95 `-58.7%`。40 个唯一 prompt：40 miss/40
rejection、0 entry/0 cached token。它是 exact cache，不是 longest-prefix trie/Radix Cache。

## 24. Graph 内 Argmax 为什么失败

把 argmax 捕获进 Graph 仍然先物化完整 vocab logits，再执行 reduction。它减少一次 Graph 外
launch，却没有 fused GEMV+max，也没有消除全局内存写入。实测吞吐 `-0.5%`、显存 `+24.4 MB`，
所以关闭。

真正 fusion 需要在 vocab 分块 GEMV 的 epilogue 做 online max reduction，直接输出 token id。

## 25. Chunked Prefill 为什么失败

C32 在 P40-P64/C128 下把一次短 Prefill 拆成更多 iteration，请求更久占用 slot/reservation，
形成更多 `(past,chunk)` group。吞吐 `-18.4%`、TTFT P95 `+397%`，所以关闭。

它不是永远无效；数千 token context、chunk-level token budget、公平调度/抢占具备后才应复测。

## 26. 为什么不继续 INT4、FP8 KV、cudaMallocAsync

当前合同没有证据：0.5B BF16 与 4096-token KV 没有 OOM，Paged Pool/Graph buffer 已预分配，
Decode 没有 `cudaMalloc` hotspot。量化会引入精度/校准/dequant kernel 风险，FP8 KV 会引入
attention 支持和数值门槛。

“路线中有”不等于“现在就做”。正确顺序是先扩展模型/上下文并 Profile 出 memory bandwidth
或容量瓶颈，再建立质量与性能合同。

---

# 第八部分：你最终应形成的工程心智模型

## 27. 四条主线

### 正确性主线

Config → Adapter → Strict Loader → Transformers/Full-Prefix Oracle → Cached/Paged/Graph 对齐。

### 状态主线

Request state → Scheduler reservation → KV pending transaction → commit/abort → terminal release。

### 性能主线

Workload contract → Profile → bottleneck hypothesis → one-variable A/B → retain/reject → regression。

### 生产主线

Async API → backpressure/timeout/cancel → metrics → benchmark → deployment/CI → external gates。

## 28. 最容易出现的错误

1. 把能生成文本等同于推理引擎完成；
2. 只看 kernel microbenchmark，不看 E2E；
3. 只看平均吞吐，不看 TTFT/TPOT P95；
4. 把 reserved、allocated、used KV 混为一谈；
5. Cache length 在所有层成功前提前提交；
6. 把 mixed-length 支持误认为高效 Ragged execution；
7. 把 CUDA Graph 说成减少模型 FLOPs；
8. 把 Graph 内两个 kernel 说成 kernel fusion；
9. 把一次负结果删除，而不是留下决策证据；
10. 在 Docker 未实测或断连门禁未授权时写“生产级全部通过”。

## 29. 讲解完成标准

完成本讲义的逐模块口头教学后，才进入个人检测。检测将覆盖：

- Tensor shape 与模型差异；
- Loader/KV/Scheduler 事务和所有权；
- Continuous Batching/CUDA Graph/Ragged 原理；
- Serving 故障路径和指标；
- 根据数据保留或拒绝优化；
- 项目边界与简历真实性。

检测不在本讲义中附标准答案，避免在回答前形成背诵提示。用户提交答案后逐题纠错；纠错完成
后再生成 30 秒、2 分钟、深挖追问和反问版本的面试模板，并据此重写简历。
