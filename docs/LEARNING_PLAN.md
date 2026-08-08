# NanoInfer 学习计划

更新日期：2026-08-09

## 固定教学流程

后续每个工程模块统一按以下顺序教学：

1. **先运行完整垂直链路**：看到输入、状态变化、输出和实测证据；
2. **再讲功能模块**：接口、数据结构、shape、所有权、生命周期和异常路径；
3. **再讲优化部分**：瓶颈证据、改进原因、优化步骤、原理、公平 A/B 和结果；
4. **完整讲解后再检测**：不会在知识尚未讲完时穿插考试；
5. **根据你的回答纠错**：区分概念错误、表达遗漏和工程边界；
6. **纠错完成后给面试模板**：包含 30 秒、2 分钟、追问和反问版本。

工程状态与个人掌握状态分开记录。代码测试通过只代表“工程完成”；只有完成检测和
纠错，才代表“已掌握”。

## 当前安排：统一回顾教学进行中

主体工程与 Profile 驱动优化已经收口，现已进入统一教学。主讲义为
[最终统一教学讲义](./FINAL_UNIFIED_TEACHING_GUIDE.zh-CN.md)。当前只进行完整知识讲解，不穿插
检测；讲义全部讲完后再统一检测、纠错和生成面试模板。

当前工程进度：M3 Paged KV、M4 Request Scheduler、M5 Grouped Continuous Batching、
M6 CUDA Graph、M7 OpenAI Serving 与 M9 Observability 已通过；M8 请求治理的一项 SSE
断连门禁待授权复跑；M10 Online Benchmark 已通过；M11 部署实现与静态契约已通过，
live Compose 受服务器缺少 Docker daemon 阻塞，SSE disconnect 仍待授权。这两项在教学中
作为项目边界明确说明，不再阻止已验证模块的知识回顾。

## 待统一教学模块：Paged KV Cache

本模块已有完整可运行垂直链路、Fixed/Paged 数值 Oracle、OOM/异常回滚测试和 RTX 5060
容量/延迟 Artifact。教学入口为
[M3 Paged KV 优化工程报告](./M3_PAGED_KV_OPTIMIZATION_REPORT.zh-CN.md)。

固定教学顺序：

1. 运行 Fixed/Paged Prefill → Decode → Release 的完整链路；
2. 讲 BlockPool、Allocator、BlockTable、RequestKVState；
3. 讲 stage/commit/abort 事务和异常路径；
4. 讲容量指标、v1 逐 token 写入瓶颈和 v2 Block chunk 优化；
5. 全部讲解完成后统一检测；
6. 根据回答纠错；
7. 纠错完成后给 30 秒、2 分钟和追问版面试模板。

个人掌握状态：**未检测，不标记已掌握**。

## 待统一教学模块：Continuous Batching

工程材料：
[M5 Continuous Batching 优化报告](./M5_CONTINUOUS_BATCHING_OPTIMIZATION_REPORT.zh-CN.md)。

后续讲解覆盖 iteration engine loop、Prefill/Decode 动态分组、mixed logical length、动态
加入退出、即时 KV 回收、Sequential 公平 A/B，以及 Grouped 与 Ragged Paged Attention
的边界。

个人掌握状态：**未检测，不标记已掌握**。

## 待统一教学模块：Request Scheduler

工程材料：
[M4 Request Scheduler 优化报告](./M4_REQUEST_SCHEDULER_OPTIMIZATION_REPORT.zh-CN.md)。

后续讲解覆盖 Request 状态机、Waiting/Running Queue、严格 FCFS、Batch/Token/KV 三重
预算、最坏长度 KV Reservation、终态资源释放、Queue Latency 和 Scheduler 开销边界。

个人掌握状态：**未检测，不标记已掌握**。

## 已完成课程材料：真实模型接入

### 模块 A：先把 Qwen 跑起来

- HF `config.json` 如何变成 NanoInfer 的不可变语义配置；
- 单文件/分片 safetensors 如何安全发现和加载；
- tokenizer、chat template、BOS/EOS/PAD 的边界；
- Qwen/Llama split weights 如何显式转换为 canonical fused weights；
- Qwen2.5-0.5B / Qwen3-0.6B 与 Transformers logits 对齐。

运行门禁：Full-Prefix、Cached Prefill、单 token Decode 的 logits 与 argmax 均有报告。

### 模块 B：讲透真实模型差异

- MHA、GQA、MQA 的张量 shape、KV 显存和计算差异；
- Qwen2 的 QKV bias；Qwen3 的显式 head_dim 和 Q/K Norm；
- HF half-rotation RoPE 与现有 interleaved RoPE 的差别；
- BF16 与 FP16 的范围、精度、Kernel fast path 和 fallback；
- strict loader 为什么必须 transactional，为什么不能静默 reshape/猜键名。

### 模块 C：Sampling

- Greedy、Temperature、Top-K、Top-P；
- Repetition Penalty 的正负 logits 处理；
- EOS、多 EOS、Stop token/字符串和流式解码边界；
- 随机种子、可复现性和非法参数门禁。

完成 A/B/C 全部讲解后，才进入该阶段检测、纠错和面试回答模板。

## 后续课程模块

1. Paged KV：BlockPool → Allocator → BlockTable → Request KV 生命周期；
2. Scheduler：Request 状态机 → Queue → FCFS → Token/KV Budget；
3. Continuous Batching：mixed length → 动态重组 → Prefill/Decode 混合；
4. CUDA Graph：静态 Buffer → Capture Bucket → Dispatcher → TPOT A/B；
5. Serving：OpenAI API → SSE → Async Request Manager → Engine 解耦；
6. 生产治理：取消、超时、准入、背压、OOM、断连、优雅退出；
7. Observability：指标语义 → Prometheus → Grafana → Trace；
8. Online Benchmark：负载生成 → 分位数 → PyTorch/vLLM 公平对比；
9. 部署与 CI：Docker/Compose → 分层测试 → CUDA 条件任务；
10. 高级优化：Prefix/Chunked、量化、融合采样、Memory Pool；
11. GPU 能力：Triton/CUTLASS/CuTe；
12. 框架对照与 upstream PR。

## 防偏航规则

- 当前主线只接受能推进下一个门禁的工作；
- 没有 Profile 不优化 Kernel，没有正确性 Oracle 不做性能结论；
- RAG/Agent 等应用能力在 Serving 主体完成后学习；
- 每完成一个核心模块，就同步项目文档、学习看板和简历证据池；
- 简历最终重写放在主体核心节点完成后，阶段性成果可先进入证据池但不夸大。
