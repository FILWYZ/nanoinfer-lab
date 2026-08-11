# NanoInfer 技术设计与运行实测报告（M0 历史基线）

> 本文记录固定 Slot 单请求 Runtime 阶段。文中的“尚未实现”属于当时状态；当前能力请以根目录
> README 和 `FINAL_OPTIMIZATION_RELEASE_REPORT.zh-CN.md` 为准。

> 从需求构思、正确性合同、运行时实现、CUDA 优化到 RTX 5060 实测

| 项目 | 内容 |
|---|---|
| 项目名称 | NanoInfer |
| 文档版本 | 1.0 |
| 更新日期 | 2026-08-07 |
| 目标平台 | 单 NVIDIA GPU，当前实测为 RTX 5060 |
| 主要路径 | Decoder-only Transformer，FP16 SDPA Cached Decode |
| 参考实现 | MiniMindLab Full-Prefix Forward |

## 1. 摘要

NanoInfer 是一个面向单 GPU、小型 Decoder-only Transformer 的教学型推理运行时。
项目从独立的 PyTorch Reference Model 出发，逐步实现了严格配置与权重加载、
Full-Prefix Forward、Prefill、单 token Decode、固定 slot 连续 KV Cache、Greedy
Generation，以及四类自定义 CUDA 融合算子。

项目采用“正确性基线 → 性能基线 → Profiler 定位 → 单变量优化 → 公平 A/B →
完整回归”的开发方法。在 RTX 5060、8 层 C512 模型、FP16 SDPA、B=1、P=128、
O=32 的固定负载下，最终速度优先版本取得：

- Cached TPOT P50：`7.200 ms → 1.467 ms`，下降约 `79.6%`；
- Cached 吞吐 P50：`138.01 → 669.66 token/s`，提升约 `385%`，即最终约为
  初始的 `4.85x`；
- Peak transient memory：`7,209,984 → 2,424,832 bytes`，下降约 `66.4%`；
- 6 组 B/P shape sweep 中，Cached TPOT 相对 Full-Prefix 加速 `3.07–3.65x`。

最终版本通过普通和 `CUDA_LAUNCH_BLOCKING=1` 两轮 73/73 全量测试；21 项自定义
算子测试通过 CUDA 13.3 compute-sanitizer memcheck，错误数为 0。

## 2. 项目动机与问题定义

### 2.1 初始问题

一个能够计算 Transformer logits 的模型还不是完整推理运行时。要支持持续生成，
还需要解决：

1. 如何精确描述模型结构和运行时容量；
2. 如何把外部 checkpoint 安全映射到内部参数；
3. 如何证明独立实现与参考模型数值一致；
4. 如何把 Full-Prefix Forward 拆成 Prefill 和 Decode；
5. 如何管理每个请求的 KV Cache、逻辑长度和生命周期；
6. 如何在不改变模型数学语义的前提下减少重复计算、临时分配、显存搬运和
   CUDA kernel launch；
7. 如何用可复现证据判断优化成功、失败或应当停止。

### 2.2 项目目标

当前阶段的目标是实现并验证以下闭环：

```text
外部模型元数据与权重
        ↓
严格 Config / Weight Contract
        ↓
独立 Full-Prefix Reference Model
        ↓
Prefill / Decode / KV Cache / Generation
        ↓
CUDA 融合快路径与 PyTorch Fallback
        ↓
正确性、性能、显存与安全验证
```

### 2.3 非目标

当前版本不宣称实现：

- Paged KV Cache；
- continuous batching 或 mixed-length batching；
- Request Scheduler、网络 API 或生产级服务；
- GQA/MQA；
- INT8、INT4、FP8 等量化路径；
- CUDA Graph；
- 对 vLLM、TensorRT-LLM 等生产引擎的性能等价。

## 3. 设计原则

### 3.1 正确性先于性能

任何优化路径在进入端到端基准前，都必须先通过对应的 PyTorch reference 或
Full-Prefix oracle。性能版本不能成为自己的正确性标准。

### 3.2 严格合同，不做静默猜测

Config、权重名称、shape、dtype、tie 关系和 Cache 容量都必须显式校验。Loader
不会依据相似名称或相反 shape 自动转置、reshape 或忽略未知权重。

### 3.3 状态提交必须具有原子语义

权重加载采用“全部验证后统一复制”；KV Cache 采用“每层物理 staging，全部层成功
后统一提交逻辑长度”。失败不能把半完成状态暴露给正常执行路径。

### 3.4 优化必须由 Profile 和 A/B 支撑

算子微基准只能说明局部实现；是否保留优化由相同工作负载下的端到端 TPOT、TTFT、
吞吐、显存、正确性回归和重新 Profile 共同决定。

## 4. 支持矩阵与配置合同

### 4.1 ModelConfig

模型配置决定数学语义和参数 shape：

```text
vocab_size                6400
hidden_size               512
intermediate_size         1408
num_hidden_layers         8
num_attention_heads       8
num_key_value_heads       8
max_position_embeddings   512
rope_theta                10000.0
rms_norm_eps              1e-6
tie_word_embeddings       true
dropout                   0.0
```

关键结构约束包括：

- 所有规模字段必须是正整数，且 `bool` 不能被当作整数；
- `hidden_size % num_attention_heads == 0`；
- `num_attention_heads % num_key_value_heads == 0`；
- `head_dim` 必须为偶数，以支持成对 RoPE；
- `rope_theta`、`rms_norm_eps` 必须有限且大于 0；
- 推理阶段要求 `dropout=0.0`。

### 4.2 RuntimeConfig

运行时配置决定执行策略和预分配容量：

```text
device                 cpu / cuda:0
dtype                  float32 / float16
max_batch_size         固定 slot 数量
max_sequence_length    每个 slot 的最大逻辑长度
cache_capacity_tokens  不小于 Bmax × Tmax
attention_backend      eager / sdpa
```

运行时最大长度不能超过模型位置容量。

### 4.3 当前支持范围

| Device | dtype | Attention | CUDA 融合快路径 |
|---|---|---|---|
| CPU | FP32 | eager / SDPA | 否，走 reference |
| CUDA | FP32 | eager / SDPA | 否，走 reference |
| CUDA | FP16 | eager / SDPA | 满足 layout 时启用 |

GQA 在结构上可以合法，但当前 P0 只支持 `Hq == Hkv` 的 MHA；这类配置会被报告为
“结构合法但当前不支持”，而不是伪装成非法模型。

实现位置：[`config.py`](../src/nanoinfer/config.py)。

## 5. Canonical Weight Names 与事务式 Strict Loader

### 5.1 内部统一名称

NanoInfer 使用稳定的 canonical names，例如：

```text
token_embedding.weight
layers.0.attention_norm.weight
layers.0.attention.qkv_proj.weight
layers.0.attention.output_proj.weight
layers.0.mlp_norm.weight
layers.0.mlp.gate_up_proj.weight
layers.0.mlp.down_proj.weight
final_norm.weight
lm_head.weight
```

MiniMind checkpoint 先由显式 Adapter 转换为 canonical state。Adapter 记录：

- 已消费的外部名称；
- 未识别名称；
- 映射冲突；
- 执行过的重命名转换。

### 5.2 Strict Loader 检查项

Loader 在修改模型前统一检查：

- missing / unexpected keys；
- mapping collisions；
- shape mismatch；
- dtype mismatch；
- 显式允许的 floating dtype conversion；
- embedding 与 LM Head 的权重共享和数值一致性。

当 `tie_word_embeddings=True` 时，目标 `lm_head.weight` 与
`token_embedding.weight` 必须共享同一 Parameter；来源若同时提供两份权重，数值也
必须一致。

### 5.3 事务式复制

```text
Adapter 转换
    ↓
全量名称 / shape / dtype / tie 验证
    ├── 任意失败：模型保持未修改
    └── 全部通过
            ↓
      准备全部目标 Tensor
            ↓
      no_grad 下统一 copy
```

共享 storage 只复制一次，避免 tied weight 被重复覆盖。

实现位置：[`weights.py`](../src/nanoinfer/weights.py)。

## 6. 模型数学结构

令 `B` 为 batch、`T` 为 token 数、`C=512`、`H=8`、`D=C/H=64`、
`I=1408`、`V=6400`。

### 6.1 参数 shape

| 参数 | Shape |
|---|---:|
| Token Embedding | `[V,C]` |
| RMSNorm Weight | `[C]` |
| QKV Projection | `[3C,C]` |
| Attention Output Projection | `[C,C]` |
| Gate/Up Projection | `[2I,C]` |
| Down Projection | `[C,I]` |
| LM Head | `[V,C]` |

### 6.2 Pre-Norm Transformer Block

每层原始数学公式为：

\[
a_l = Attention(RMSNorm(x_l))
\]

\[
h_l = x_l + a_l
\]

\[
m_l = MLP(RMSNorm(h_l))
\]

\[
x_{l+1} = h_l + m_l
\]

最终输出：

\[
logits = LMHead(RMSNorm(x_L))
\]

RMSNorm 对低精度输入使用 FP32 平方和；RoPE 只旋转 Q/K，V 原样进入 Cache；
SwiGLU 为 `SiLU(gate) * up`。

实现位置：[`model.py`](../src/nanoinfer/model.py)、
[`rope.py`](../src/nanoinfer/rope.py)、[`ops.py`](../src/nanoinfer/ops.py)。

## 7. 总体架构

```mermaid
flowchart TD
    A["Model / Runtime Config"] --> B["Strict Validation"]
    C["MiniMind Checkpoint"] --> D["Explicit Adapter"]
    D --> E["Canonical State"]
    E --> F["Transactional Strict Loader"]
    B --> G["NanoInferModel"]
    F --> G
    G --> H["ReferenceExecutor"]
    H --> I["Fixed-slot KV Cache"]
    H --> J["Full-Prefix"]
    H --> K["Prefill"]
    H --> L["Single-token Decode"]
    K --> M["Greedy Generation"]
    L --> M
    N["Python Reference Ops"] --> G
    O["CUDA Extension Fast Paths"] --> G
```

主要模块职责：

| 模块 | 职责 |
|---|---|
| Config | 模型语义、运行容量和支持矩阵 |
| Weight Adapter / Loader | 外部名称归一化、全量验证、事务式复制 |
| Model | 独立 Transformer 数学实现 |
| KVCacheStorage | 物理 K/V、slot、逻辑长度与原子提交 |
| ReferenceExecutor | Full-Prefix、Prefill、Decode 接口和输入合同 |
| Generation | EOS/PAD、长度、finish reason、异常回收 |
| Ops / CUDA Extension | Reference fallback 与 FP16 融合快路径 |
| Benchmark / Profiler | 可复现延迟、吞吐、显存和热点证据 |

## 8. KV Cache 与请求状态

### 8.1 物理布局

K 和 V 分别预分配为：

```text
[layers, slots, Hkv, Tmax, head_dim]
```

主配置 `L=8, S=1, Hkv=8, Tmax=512, D=64, FP16` 下，K/V 合计约 8 MiB。

每个 slot 维护：

- leased / free 状态；
- logical length；
- 对应物理 K/V 区域。

Batch 内 slot 必须唯一且已租用。当前 batched path 要求所有 slot 逻辑长度相同。

### 8.2 Zero-Copy Read

连续 slot 使用 `narrow` 返回共享底层 storage 的 view；非连续 slot 先裁剪逻辑
token 前缀，再使用 `index_select` gather，避免复制未使用的 `Tmax` 容量。

position 和 slot indices 在 Cache 初始化时预建，热路径使用 `narrow/expand` 生成
view，避免逐 token 创建小 CUDA Tensor。

### 8.3 Physical Staging 与 Logical Commit

```text
当前逻辑长度 = P
    ↓
每层把新 K/V 写入物理位置 [P:P+T]
    ↓
层内 Attention 可通过 read_staged_layer 读取历史 + 当前区域
    ↓
全部 Transformer 层成功
    ↓
commit_append：逻辑长度 P → P+T
```

若中途失败，部分物理数据可能存在，但逻辑长度不变，正常读取路径不可见，下次重试
可以覆盖同一位置。

实现位置：[`cache.py`](../src/nanoinfer/cache.py)。

## 9. Prefill、Decode 与 Generation

### 9.1 Prefill

输入 `input_ids: [B,P]`，要求 Cache slot 为空。执行完整 prompt 的模型计算，把每层
旋转后的 K 和原始 V 写入 `0:P`，全部层成功后提交逻辑长度为 P。

Prefill 中 `Tq == Tk` 且 past=0，SDPA 使用 `is_causal=True`，不物化显式 bool mask。

### 9.2 Decode

Decode 输入固定为 `[B,1]`。只计算新 token 的 Q/K/V，把新 K/V 写入位置
`past_length`，Attention 读取 `[0:past_length+1]`。

单 query 位于最后绝对位置，传入的所有 K/V 均满足因果可见性，因此该结构化路径使用
`is_causal=False`，无需额外 mask。非规则 chunked append 保留绝对位置 mask fallback。

### 9.3 Greedy Generation

```text
Lease Slot
    ↓
Prefill Prompt → 第一个新 token
    ↓
若未结束，将上一个新 token 送入 Decode
    ↓
Argmax → EOS / 长度判断
    ↓
循环或结束
    ↓
finally Release Slot
```

生成 O 个 token 时执行 1 次 Prefill 和 O-1 次 Decode，最终 Cache 长度为
`P+O-1`。Batch 中已结束样本后续填 PAD，但真实 `sequence_lengths` 不再增加。

外部 prompt 必须严格校验 token 值；来自模型内部 `argmax` 的 Decode token 可使用
`trusted_token_ids=True`，避免重复 GPU→CPU 范围检查同步。

实现位置：[`executor.py`](../src/nanoinfer/executor.py)、
[`generation.py`](../src/nanoinfer/generation.py)。

## 10. CUDA Extension 设计

### 10.1 接入层次

```text
Python Wrapper：输入合同、Fast Path/Fallback、A/B 开关
    ↓
PyTorch Dispatcher：Schema、Mutation Alias
    ↓
FakeTensor：输出 shape/dtype/device metadata
    ↓
C++：CUDA/device/dtype/shape/layout/范围检查
    ↓
CUDA：在 PyTorch current stream 上执行
```

C++ 入口使用 `CUDAGuard` 和 `getCurrentCUDAStream`，避免错误 device 或 default
stream 数据竞争；launch 错误通过 `C10_CUDA_CHECK` 转换为 PyTorch 异常。

### 10.2 Fused RoPE + KV Append

一个线程处理一个 `(B,H,T,D/2)` RoPE 维度对，同时：

- 旋转 Q 并输出 contiguous rotated Q；
- 旋转 K 并直接写入目标 Cache slot/position；
- 原样把 V 写入 V Cache；
- 支持来自 QKV chunk/transpose 的 regular stride；
- 支持 FP16 或 FP32 cos/sin cache。

该设计删除 rotated K 临时 Tensor，以及 `new K/V → cat → copy` 链路。

源码：[`rope_kv_append_kernel.cu`](../csrc/rope_kv_append_kernel.cu)、
[`rope_kv_append_op.cpp`](../csrc/rope_kv_append_op.cpp)。

### 10.3 Fused RMSNorm

一个 block 处理一行，256 threads 以固定步长遍历 hidden dimension：

1. FP16 输入转 FP32，使用 `fmaf` 累加平方和；
2. warp 内 `__shfl_down_sync` 归约；
3. 8 个 warp 结果写 shared memory；
4. 第一个 warp 完成 block 归约并计算 `rsqrtf`；
5. 第二遍读取输入，乘 inverse RMS 和 weight，舍入回 FP16。

源码：[`rmsnorm_kernel.cu`](../csrc/rmsnorm_kernel.cu)、
[`rmsnorm_op.cpp`](../csrc/rmsnorm_op.cpp)。

### 10.4 Fused SwiGLU

一个线程处理一个输出元素。Gate/Up 来自 `[B,T,2I]` packed projection 的 chunk，
因此支持 last-dimension contiguous、row stride 为 `2I` 的 regular-strided layout，
无需额外 `.contiguous()`。

为匹配 PyTorch FP16 操作顺序，kernel 在 FP32 计算 SiLU 后显式舍入为 FP16，再与
Up 相乘并再次舍入。

源码：[`swiglu_kernel.cu`](../csrc/swiglu_kernel.cu)、
[`swiglu_op.cpp`](../csrc/swiglu_op.cpp)。

### 10.5 Fused Add + RMSNorm

一个 block 同时输出 residual sum 和 normalized tensor：

1. FP16 input/residual 转 FP32 相加；
2. residual sum 先舍入并保存为 FP16；
3. 使用舍入后的值进行 FP32 RMS reduction；
4. 输出 FP16 normalized tensor。

先舍入再归一化保留原始 `FP16 add → RMSNorm reads FP16` 的数值屏障，避免融合后
偷偷使用未舍入的 FP32 residual sum。

源码：[`add_rmsnorm_kernel.cu`](../csrc/add_rmsnorm_kernel.cu)、
[`add_rmsnorm_op.cpp`](../csrc/add_rmsnorm_op.cpp)。

## 11. 跨层延迟残差调度

原始相邻计算为：

```text
x_(l+1) = h_l + mlp_l
next_attention_input = RMSNorm(x_(l+1))
```

代入后：

```text
next_attention_input = RMSNorm(h_l + mlp_l)
```

最终路径暂存 `h_l` 和 `mlp_l`，在下一层用 Add+RMSNorm 一次消费；最后一层由
Final Norm 消费。这样删除普通 MLP residual add kernel，并把下一层 Attention Norm
并入已有融合算子。

该优化保持 FP16 residual sum 的舍入顺序，但延长 pending MLP residual 的生命周期，
因此最终速度版本增加 512 KiB transient memory。可以通过
`NANOINFER_DISABLE_DEFERRED_RESIDUAL=1` 关闭。

## 12. 性能工程过程

### 12.1 初始基线与热点

初始 8-step Decode Profile 中主要出现：

| Operator | Calls | 主要问题 |
|---|---:|---|
| `aten::mm` | 264 | 小型 GEMV/GEMM |
| `aten::index_select` | 264 | Cache slot 和 RoPE 查表 |
| `aten::cat` | 256 | 历史/新 K/V 与 RoPE 中间链 |
| `aten::copy_` | 1040 | Cache 写入、contiguous 和中间搬运 |

初始 Cached TPOT 比 Full-Prefix 慢，说明理论 FLOPs 节省被小 kernel launch、分配和
内存搬运淹没。

### 12.2 累积版本记录

下表用于展示工程演进。不同日期的绝对值会受运行状态影响，单项收益归因以随后列出的
配对 A/B 为准。

| 阶段 | TPOT P50 | Throughput P50 | Transient | 结论 |
|---|---:|---:|---:|---|
| 初始 Cached | 7.200 ms | 138.01 tok/s | 7,209,984 B | 慢于 Full-Prefix |
| Contiguous-slot zero-copy | 6.843 ms | 144.48 tok/s | 6,161,408 B | 保留 |
| Direct staging reference v2 | 6.986 ms | 141.90 tok/s | 1,967,104 B | 内存成功、速度失败；保留为 oracle |
| Fused RoPE+KV Append v1 | 3.783 ms | 263.13 tok/s | 1,967,104 B | 核心收益，保留 |
| Slot metadata reuse | 3.410 ms | 292.26 tok/s | 1,968,128 B | 保留 |
| Trusted internal decode | 3.353 ms | 296.21 tok/s | 1,968,128 B | 保留 |
| Position metadata reuse | 1.642 ms | 599.50 tok/s | 1,966,080 B | 保留 |
| Fused SwiGLU | 1.613 ms | 610.32 tok/s | 1,900,544 B | 保留 |
| Fused Add+RMSNorm | 1.566 ms | 626.22 tok/s | 1,900,544 B | 保留 |
| Deferred residual | 1.467 ms | 669.66 tok/s | 2,424,832 B | 速度优先默认项 |

### 12.3 关键配对 A/B

| 优化 | 对照 → 优化 | TPOT P50变化 | Throughput P50变化 |
|---|---|---:|---:|
| Zero-copy Cache | 7.200 → 6.843 ms | -4.95% | +4.69% |
| Trusted Decode | 3.439 → 3.353 ms | 约 -2.5% | 约 +3.1% |
| Fused RMSNorm | 3.411 → 2.132 ms | 约 -37.5% | 约 +60.8% |
| Structural SDPA Mask | 2.783 → 1.675 ms | 约 -39.8% | 约 +66.7% |
| Position Reuse | 1.675 → 1.642 ms | 约 -2.0% | 约 +2.1% |
| Fused SwiGLU | 1.679 → 1.613 ms | -3.92% | +5.21% |
| Fused Add+RMSNorm | 1.607 → 1.566 ms | -2.53% | +4.10% |
| Deferred Residual | 1.558 → 1.467 ms | -5.83% | +6.22% |

Add+RMSNorm 的第一次关闭实验同时绕过了已有 fused RMSNorm，产生约 33% 的虚高
收益。发现对照不公平后废弃该结论，修正开关为“普通 Add + 已有 fused RMSNorm”并
重新测量。最终报告只使用修正后的单变量 A/B。

## 13. 实验设计与指标合同

### 13.1 主工作负载

| 项目 | 值 |
|---|---:|
| GPU | NVIDIA GeForce RTX 5060 |
| Python | 3.12.3 |
| PyTorch | 2.13.0+cu130 |
| PyTorch CUDA | 13.0 |
| nvcc | CUDA 13.3 |
| 编译架构 | `sm_120` |
| 模型 | L8/C512/I1408/H8/V6400 |
| 执行 | FP16 SDPA |
| 负载 | B1/P128/O32 |
| 输入 | 固定 seed 的 synthetic token IDs |

该基准不包含 tokenizer、网络、排队或多请求调度时间。

### 13.2 指标定义

- **TTFT**：Prefill/Full-Prefix Forward 加第一个 greedy argmax；
- **TPOT**：首 token 后每次 Decode/Full-Prefix iteration 加 argmax；
- **Generation latency**：TTFT 加全部 TPOT；
- **Throughput**：`batch_size × output_tokens / generation wall time`；
- **Peak transient memory**：模型与 Cache 初始化后，单次请求的峰值 allocated 增量。

每个 token iteration 计时前后执行 CUDA synchronize，测量同步单请求实际等待时间；
纯 kernel 时间由 CUDA Event microbenchmark 和 PyTorch Profiler 补充。

## 14. 最终运行实测

### 14.1 主负载结果

| 指标 | 初始 Cached | 最终 Cached | 变化 |
|---|---:|---:|---:|
| TTFT P50 | 7.419 ms | 1.837 ms | 约 -75.2% |
| TPOT P50 | 7.200 ms | 1.467 ms | -79.6% |
| Throughput P50 | 138.01 tok/s | 669.66 tok/s | +385% |
| Peak Transient | 7,209,984 B | 2,424,832 B | -66.4% |
| Static Allocated | 68,305,920 B | 68,310,528 B | 基本不变 |

原始数据：

- [初始基线](../artifacts/day06_performance_baseline/b1_p128_o32_fp16_sdpa_baseline_v1.json)
- [最终版本](../artifacts/day07_rmsnorm/b1_p128_o32_deferred_residual_on_v1_repeat20.json)
- [最终汇总](../artifacts/day07_rmsnorm/optimization_summary.json)

### 14.2 最终 Shape Sweep

| B | P | Cached TTFT P50 | Cached TPOT P50 | Throughput P50 | Cached TPOT / Full 加速 |
|---:|---:|---:|---:|---:|---:|
| 1 | 32 | 1.859 ms | 1.444 ms | 686.10 tok/s | 3.31x |
| 1 | 128 | 1.935 ms | 1.499 ms | 641.05 tok/s | 3.25x |
| 1 | 256 | 1.918 ms | 1.517 ms | 642.27 tok/s | 3.16x |
| 4 | 32 | 1.912 ms | 1.566 ms | 2481.73 tok/s | 3.07x |
| 4 | 128 | 1.990 ms | 1.596 ms | 2429.51 tok/s | 3.09x |
| 4 | 256 | 2.735 ms | 1.574 ms | 2449.88 tok/s | 3.65x |

原始数据：[shape_sweep_summary.json](../artifacts/day07_final_shape_sweep/shape_sweep_summary.json)。

### 14.3 最终 Decode Profile

8 个 Decode step 的 CUDA self time 主要分布为：

| 热点 | CUDA Self占比 | Calls |
|---|---:|---:|
| GEMV/GEMM | 69.11% | 264 `aten::mm` |
| FlashAttention | 17.40% | 64 |
| Add+RMSNorm | 6.97% | 128 |
| RoPE+KV Append | 3.26% | 64 |
| SwiGLU | 1.82% | 64 |
| Standalone RMSNorm | 0.44% | 8 |

普通 `aten::add` 已从热点表消失；独立 RMSNorm 只剩每个 step 第一层 Attention Norm。
公开仓库保留 [Profile 摘要](../artifacts/day07_rmsnorm/deferred_residual_v1_profile_summary.json)。
完整 trace 体积较大，不纳入 Git；可按第 16.6 节命令重新生成。

## 15. 正确性与安全验证

### 15.1 测试层次

| 层次 | 验证内容 |
|---|---|
| Config | 类型、范围、字段、结构和支持矩阵 |
| Strict Loader | key、shape、dtype、tie、失败前不修改 |
| Reference Model | CPU/CUDA、FP32/FP16、eager/SDPA 与 MiniMind |
| KV Cache | lease/release、容量、view/gather、staging/commit |
| Cached Execution | Prefill/Decode 每步与 Full-Prefix logits 对齐 |
| Generation | EOS、PAD、真实长度、finish reason、异常回收 |
| Operators | 多 shape、stride、zero input、current stream、opcheck |
| Performance | warmup、raw samples、P50/P95、paired A/B、shape sweep |

### 15.2 最终结果

- 普通全量测试：73/73；
- `CUDA_LAUNCH_BLOCKING=1`：73/73；
- 自定义算子 compute-sanitizer memcheck：21/21，`ERROR SUMMARY: 0 errors`；
- CUDA 条件测试在 RTX 5060 上实际运行，无 CUDA skip；
- Full-Prefix 与 Cached greedy token 一致，并在既定 FP16 容差内比较 logits。

## 16. 构建与复现

以下命令均从仓库的 `NanoInfer/` 目录执行。先安装与本机 CPU/CUDA 环境匹配的
PyTorch，再创建并激活项目虚拟环境。

### 16.1 编译 CUDA Extension

```bash
TORCH_CUDA_ARCH_LIST=12.0 \
MAX_JOBS=4 \
python setup_cuda.py build_ext --inplace
```

CUDA 13.3 nvcc 编译 PyTorch 2.13.0+cu130 extension 时会给出 minor version mismatch
warning；当前 sm_120 构建、测试和运行均成功。

### 16.2 全量测试

```bash
MINIMINDLAB_ROOT=/path/to/MiniMindLab \
PYTHONPATH=src \
python -m unittest discover -s tests -v
```

### 16.3 CUDA阻塞回归

```bash
CUDA_LAUNCH_BLOCKING=1 \
MINIMINDLAB_ROOT=/path/to/MiniMindLab \
PYTHONPATH=src \
python -m unittest discover -s tests -v
```

### 16.4 Compute Sanitizer

```bash
PYTHONPATH=src \
compute-sanitizer \
  --tool memcheck --error-exitcode=99 \
  python -m unittest -v tests/test_ops.py
```

### 16.5 主性能基准

```bash
PYTHONPATH=src \
python scripts/run_performance_baseline.py \
  --device cuda:0 --dtype float16 --attention-backend sdpa \
  --batch-size 1 --prompt-length 128 --output-tokens 32 \
  --warmup-runs 3 --measured-runs 20 \
  --output artifacts/reproduction_b1_p128_o32.json
```

### 16.6 Shape Sweep与Profiler

```bash
PYTHONPATH=src \
python scripts/run_end_to_end_shape_sweep.py \
  --output-dir artifacts/reproduction_shape_sweep \
  --warmup-runs 2 --measured-runs 5
```

```bash
PYTHONPATH=src \
python scripts/profile_cached_decode.py \
  --profile-steps 8 \
  --trace artifacts/reproduction_trace.json \
  --summary artifacts/reproduction_profile_summary.json
```

## 17. 源码与Artifact索引

### 17.1 核心源码

- [`config.py`](../src/nanoinfer/config.py)：配置和支持矩阵；
- [`weights.py`](../src/nanoinfer/weights.py)：Adapter与Strict Loader；
- [`model.py`](../src/nanoinfer/model.py)：Reference Model和最终调度；
- [`cache.py`](../src/nanoinfer/cache.py)：固定slot KV Cache；
- [`executor.py`](../src/nanoinfer/executor.py)：Full-Prefix、Prefill和Decode；
- [`generation.py`](../src/nanoinfer/generation.py)：Greedy Generation；
- [`ops.py`](../src/nanoinfer/ops.py)：Reference/Fast Path Dispatch；
- [`benchmark.py`](../src/nanoinfer/benchmark.py)：性能指标合同。

### 17.2 CUDA源码

- [`rope_kv_append_kernel.cu`](../csrc/rope_kv_append_kernel.cu)
- [`rmsnorm_kernel.cu`](../csrc/rmsnorm_kernel.cu)
- [`swiglu_kernel.cu`](../csrc/swiglu_kernel.cu)
- [`add_rmsnorm_kernel.cu`](../csrc/add_rmsnorm_kernel.cu)
- [`setup_cuda.py`](../setup_cuda.py)

### 17.3 主要证据

- [初始性能基线](../artifacts/day06_performance_baseline/b1_p128_o32_fp16_sdpa_baseline_v1.json)
- [初始 Decode Profile](../artifacts/day06_performance_baseline/cached_decode_profile_summary.json)
- [RoPE+KV融合微基准](../artifacts/day06_performance_baseline/rope_kv_append_microbenchmark_v1.json)
- [RMSNorm微基准](../artifacts/day07_rmsnorm/rmsnorm_microbenchmark_v1.json)
- [SwiGLU微基准](../artifacts/day07_rmsnorm/swiglu_microbenchmark_v1.json)
- [Add+RMSNorm微基准](../artifacts/day07_rmsnorm/add_rmsnorm_microbenchmark_v1.json)
- [最终A/B](../artifacts/day07_rmsnorm/b1_p128_o32_deferred_residual_on_v1_repeat20.json)
- [最终Profile](../artifacts/day07_rmsnorm/deferred_residual_v1_profile_summary.json)
- [最终Shape Sweep](../artifacts/day07_final_shape_sweep/shape_sweep_summary.json)
- [优化汇总](../artifacts/day07_rmsnorm/optimization_summary.json)

## 18. 工程边界与后续路线

最终 Profile 中约 `86.5%` CUDA self time 已集中于供应商 GEMV/GEMM 和
FlashAttention。继续以教学型手写 kernel 替换成熟实现，预计进入高风险、低收益区。

若进入下一阶段，应建立新的需求与验收合同，优先方向为：

1. 加载真实 checkpoint，建立真实 prompt/生成长度分布；
2. GQA/MQA 与对应 KV Cache布局；
3. mixed-length continuous batching 和 Request Scheduler；
4. Paged KV Cache与block table；
5. CUDA Graph或其他CPU launch amortization方案；
6. INT8/INT4/FP8量化及精度评估；
7. API、取消、超时、监控和并发压力测试。

这些方向会改变当前支持矩阵、状态模型或数值合同，不应被描述成当前版本已实现。

## 19. 结论

NanoInfer完成了从“参考模型能运行”到“可验证的Cached Decode推理运行时”的完整闭环。
项目的主要成果不只是最终延迟数字，还包括：

- 明确的配置、权重、数学和状态合同；
- 可回退、可A/B的PyTorch/CUDA双路径；
- 具有原子提交语义的KV Cache；
- 依据Profiler消除大Cache gather、K/V cat、显式mask和细粒度归一化链；
- 对FP16舍入顺序、current stream、Dispatcher schema和mutation alias的工程处理；
- 普通测试、阻塞测试、sanitizer、微基准、端到端A/B和多shape验证组成的证据链。

在当前单GPU、MHA、FP16、固定slot范围内，最终版本已经达到可以稳定复现、用于教学、
项目展示和后续量化/调度研究的状态；它不等同于生产级服务引擎，但具备继续演进所需的
核心执行链和性能工程基础。
