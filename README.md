# NanoInfer

面向单 GPU Decoder-only Transformer 的可审计 PyTorch/CUDA 推理运行时。

> A compact inference runtime that makes weight contracts, cached execution,
> CUDA fast paths, performance methodology, and current limitations explicit.

## 一分钟了解项目

NanoInfer 从独立 PyTorch Reference Model 出发，完成了严格权重加载、Full-Prefix、
Prefill、单 token Decode、Fixed/Paged KV Cache 和可配置 Sampling，并使用四类
自定义 CUDA 融合算子优化 FP16 Cached Decode。

当前已完成 Hugging Face/Qwen 接入以及 Paged KV 的 BlockPool、Allocator、BlockTable、
Request KV 状态、事务回滚和容量指标，并完成 FCFS Request Scheduler、三重 Admission
Budget、终态资源释放、Grouped Continuous Batching，以及 Batch×Context CUDA Graph
Dispatcher；现在还具备异步 Request Manager、OpenAI-compatible API 和 SSE。生产级
请求治理、Prometheus/Grafana Observability 与 Online Benchmark 已形成代码、故障矩阵、
真实 Qwen/RTX 5060 证据和 vLLM 公平对比；部署工程、多阶段 GPU 镜像、分层 CI、Ragged
Paged Decode、Prefill 显存优化和 Exact Prefix Cache 已形成最终工程候选版。Profile 不支持
继续优先投入 INT4/FP8/Memory Pool，三项负优化也已留档。其中容器 live gate 受服务器缺少
Docker daemon 阻塞，SSE client-disconnect 门禁仍待授权复跑。执行顺序与
完成门禁见 [ROADMAP.md](./docs/ROADMAP.md)，教学与个人验收顺序见
[LEARNING_PLAN.md](./docs/LEARNING_PLAN.md)。

主负载：RTX 5060、L8/C512/I1408/H8、FP16 SDPA、B1/P128/O32。

| Metric | Initial Cached | Final Cached | Change |
|---|---:|---:|---:|
| TPOT P50 | `7.200 ms` | `1.467 ms` | `-79.6%` |
| Throughput P50 | `138.01 tok/s` | `669.66 tok/s` | `4.85x` final |
| Peak transient memory | `7,209,984 B` | `2,424,832 B` | `-66.4%` |

验证结果：

- 6 组 B/P Shape Sweep：Cached 相对 Full-Prefix TPOT 提速 `3.07-3.65x`；
- 除待授权复跑的 1 项 SSE 断连门禁外，172 项测试在普通与
  `CUDA_LAUNCH_BLOCKING=1` 模式均通过；
- 21/21 自定义算子通过 Compute Sanitizer memcheck，`0 errors`；
- MiniMind 同权重 Full-Prefix 作为外部正确性 Oracle。

## 解决了什么问题

一个能输出 logits 的模型并不等于推理运行时。NanoInfer 将以下问题组织成可测试的
工程闭环：

1. Config 如何区分结构合法、当前支持与运行容量；
2. 外部 checkpoint 如何显式映射并在失败时保持模型未修改；
3. Cached step 如何逐步对齐 Full-Prefix Oracle；
4. KV Cache 如何管理物理写入、逻辑长度、slot 生命周期与异常恢复；
5. 如何用 Profiler 和公平 A/B 识别真正的端到端优化，而不是只展示算子微基准。

## 实现范围

### Runtime

- immutable `ModelConfig` / `RuntimeConfig` 与支持矩阵；
- explicit MiniMind-to-canonical weight adapter；
- explicit Hugging Face Llama/Qwen-to-canonical weight adapter；
- HF config、单文件/分片 safetensors 和 tokenizer 接口；
- transactional Strict Loader：key、shape、dtype、tie、collision；
- PyTorch Reference Model：RMSNorm、RoPE、MHA、SwiGLU；
- GQA/MQA、QKV bias、显式 head dimension、Q/K Norm 与两类 RoPE layout；
- Full-Prefix、Prefill、单 token Decode；
- 生成专用 Prefill last-token-only Final Norm/LM Head，P128 瞬时显存 `-82.7%`；
- `[layers, slots, Hkv, Tmax, head_dim]` 连续 K/V storage；
- slot lease/release、容量检查、逻辑长度与 staged append；
- `[layers, blocks, Hkv, block_size, head_dim]` Paged KV Block Pool；
- BlockAllocator、BlockTable、RequestKVState、事务式 append/abort 和 OOM 回滚；
- Fixed/Paged 运行时选择以及 utilization、reservation efficiency、物理字节指标；
- Request 状态机、Waiting/Running Queue、严格 FCFS 与 Batch/Token/KV Admission；
- FINISHED/CANCELLED/TIMEOUT/FAILED 的统一 Slot、Block 和 Reservation 释放；
- iteration 级 Continuous Batch、动态加入/退出、混合 Prefill/Decode 和即时 KV 回收；
- 可配置 Chunked Prefill 与非空 KV prompt append（短上下文 A/B 负收益，默认关闭）；
- Paged KV prepare/replay/commit 外部写事务与静态 Tensor BlockTable；
- Exact Prefix KV LRU：完整 block 引用计数共享、partial tail 私有恢复、关停释放；
- B1/B2/B4/B8/B16 × Context Bucket CUDA Graph Dispatcher；
- 基于逐行 position/BlockTable 的 Ragged Paged Decode 与异长 KV 原子事务；
- Continuous Engine 可选 Graph Decode、lazy capture、安全 fallback 和 Graph 指标；
- Async Request Manager、线程安全 ModelRunner 与 Continuous Engine 后台驱动；
- OpenAI completions/chat/models、SSE、health 与 Prometheus text metrics；
- Cancellation、Timeout、Admission、Queue Limit、Backpressure、故障回收与优雅退出；
- TTFT/TPOT/E2E/Queue/Prefill/Decode Histogram、Request/Token/Batch/KV/GPU 指标；
- Prometheus scrape 配置与 Grafana 9 面板 provisioning；
- 1/5/10/20 req/s open-loop benchmark、逐请求 trace 与自动对比报告；
- Exact/Ragged 公平 A/B：20 req/s 下 Decode group `-56.6%`、Token throughput `+56.2%`；
- 重复 prompt Prefix Cache A/B：TTFT P95 `-70.5%`、E2E P95 `-58.7%`；
- EOS、PAD、最大新 token、finish reason 与异常回收。
- Greedy、Temperature、Top-K、Top-P、Repetition Penalty、多 EOS、Stop token
  sequence 与可复现随机种子。

### CUDA fast paths

- fused RoPE + KV append；
- fused RMSNorm；
- fused SwiGLU；
- fused residual Add + RMSNorm；
- PyTorch Dispatcher、FakeTensor/opcheck、current CUDA stream；
- contiguous FP16 快路径和可审计 PyTorch fallback。

### Retained optimizations

- 连续 slot 的 zero-copy Cache view；
- slot/position metadata 复用；
- trusted internal Decode token validation；
- Prefill 与 single-query Decode 的结构化 SDPA Mask；
- 跨层 deferred residual scheduling。

## 架构

```mermaid
flowchart TD
    A["Model / Runtime Config"] --> B["Support validation"]
    C["External checkpoint"] --> D["Explicit adapter"]
    D --> E["Canonical state"]
    E --> F["Transactional strict loader"]
    B --> G["NanoInferModel"]
    F --> G
    G --> H["Full-prefix oracle path"]
    G --> I["Prefill"]
    G --> J["Single-token Decode"]
    I --> K["Fixed / Paged KV Cache"]
    J --> K
    I --> L["Greedy generation"]
    J --> L
    M["PyTorch fallback"] --> G
    N["CUDA extension fast paths"] --> G
```

更详细的所有权、状态提交和快路径设计见
[ARCHITECTURE.md](./docs/ARCHITECTURE.md)。

## 快速开始

### 1. 安装 Reference Runtime

```bash
cd NanoInfer
python -m venv .venv
source .venv/bin/activate

# 先安装与本机 CPU/CUDA 环境匹配的 PyTorch
python -m pip install -e .
```

### 2. 运行不依赖外部 Oracle 的测试

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

未设置 `MINIMINDLAB_ROOT` 时，3 个 MiniMind 集成测试模块会明确显示为 skipped；
Config、Loader、Cache、Benchmark、Comparison 等自包含测试仍会运行。

安装 HF 可选依赖：

```bash
python -m pip install -e '.[hf]'
```

使用已下载到本地的 Qwen/Llama 目录运行 Transformers Oracle：

```bash
PYTHONPATH=src python scripts/run_hf_validation.py \
  --model-path /path/to/Qwen2.5-0.5B \
  --device cuda:0 \
  --dtype bfloat16 \
  --output artifacts/hf_qwen25_validation.json
```

### 3. 构建 CUDA Extension

```bash
TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=4 \
python setup_cuda.py build_ext --inplace
```

`12.0` 对应本项目实测 RTX 5060。其他 GPU 请按实际 Compute Capability 设置。

### 4. 运行端到端基准

```bash
PYTHONPATH=src python scripts/run_performance_baseline.py \
  --device cuda:0 \
  --dtype float16 \
  --attention-backend sdpa \
  --batch-size 1 \
  --prompt-length 128 \
  --output-tokens 32 \
  --warmup-runs 3 \
  --measured-runs 20 \
  --output artifacts/reproduction_b1_p128_o32.json
```

完整测试矩阵、MiniMind Oracle 接入、阻塞回归和 Compute Sanitizer 命令见
[VALIDATION.md](./docs/VALIDATION.md)。

Docker Compose、Prometheus 和 Grafana 的启动方式见
[DEPLOYMENT.zh-CN.md](./docs/DEPLOYMENT.zh-CN.md)。

## 性能工程结论

初始 Cached Decode 比 Full-Prefix 更慢。Profiler 表明理论 FLOPs 节省被 Cache gather、
K/V concat、显式 mask、细粒度归一化和大量小 kernel launch 抵消。最终版本逐步删除
这些热路径开销，使主要 CUDA self time 回到供应商 GEMV/GEMM 与 FlashAttention。

最终 8-step Decode Profile：

| Hotspot | CUDA self time |
|---|---:|
| GEMV/GEMM | `69.11%` |
| FlashAttention | `17.40%` |
| Add+RMSNorm | `6.97%` |
| RoPE+KV append | `3.26%` |
| SwiGLU | `1.82%` |
| Standalone RMSNorm | `0.44%` |

详细阶段结果与公平基线说明见 [PERFORMANCE.md](./docs/PERFORMANCE.md)。

## 目录结构

```text
NanoInfer/
├── src/nanoinfer/       # Config、Loader、Model、Cache、Executor、Generation
├── csrc/                # CUDA kernels 与 PyTorch C++ registration
├── tests/               # 单元、集成、CUDA operator tests
├── scripts/             # benchmark、profile、shape sweep、validation
├── artifacts/           # 精选结构化结果与可核对原始样本
├── docs/                # 架构、性能、验证、完整技术报告
├── pyproject.toml       # Reference Runtime package
└── setup_cuda.py        # Optional CUDA Extension build
```

## 文档

- [运行时架构](./docs/ARCHITECTURE.md)
- [性能优化与实测](./docs/PERFORMANCE.md)
- [验证与复现](./docs/VALIDATION.md)
- [完整技术报告](./docs/TECHNICAL_REPORT.zh-CN.md)
- [HF/Qwen 真实模型验证](./docs/HF_QWEN_VALIDATION.md)
- [HF/Qwen 阶段优化报告](./docs/PHASE1_HF_QWEN_OPTIMIZATION_REPORT.zh-CN.md)
- [M3 Paged KV 优化工程报告](./docs/M3_PAGED_KV_OPTIMIZATION_REPORT.zh-CN.md)
- [M4 Request Scheduler 优化报告](./docs/M4_REQUEST_SCHEDULER_OPTIMIZATION_REPORT.zh-CN.md)
- [M5 Continuous Batching 优化报告](./docs/M5_CONTINUOUS_BATCHING_OPTIMIZATION_REPORT.zh-CN.md)
- [M6 CUDA Graph 优化报告](./docs/M6_CUDA_GRAPH_OPTIMIZATION_REPORT.zh-CN.md)
- [M7 OpenAI Serving 优化报告](./docs/M7_OPENAI_SERVING_OPTIMIZATION_REPORT.zh-CN.md)
- [后续工程 Roadmap](./docs/ROADMAP.md)
- [模块化学习计划](./docs/LEARNING_PLAN.md)
- [结构化优化汇总](./artifacts/day07_rmsnorm/optimization_summary.json)
- [最终 Shape Sweep](./artifacts/day07_final_shape_sweep/shape_sweep_summary.json)

## 当前边界

- 单 GPU；GQA/MQA 已进入 Reference 路径，现有 RoPE+KV CUDA 融合算子仍只加速
  interleaved-RoPE MHA/FP16，HF GQA/BF16 走可审计 fallback；
- Cached batch 要求所有 slot 逻辑长度相同；
- Paged KV 已完成正确性与容量管理基线，但 Attention 前仍会 materialize 连续 K/V，
  尚无直接消费 BlockTable 的 Paged Attention CUDA Kernel；
- Continuous Batching 已支持 mixed-length Grouped 执行，但不同 cache length 尚不能进入
  同一个 ragged Paged Attention Tensor Batch；
- OpenAI API/SSE 已可运行，但尚无生产级 cancellation/backpressure、量化或多 GPU；
- CUDA 快路径面向 contiguous FP16，其余情况走 Reference fallback；
- 既有性能基准使用 synthetic token IDs，不包含 tokenizer、网络与排队时间；真实
  Qwen 已完成正确性验证，但尚未完成在线 Serving 性能基准；
- 本项目展示推理执行链和性能工程，不宣称为生产级服务引擎。
