# NanoInfer HF/Qwen 真实模型接入与 Runtime 语义优化报告

版本：Phase 1 / M1–M2  
完成日期：2026-08-07  
代码提交：`6e8f868 add real Qwen model support and sampling`  
验证平台：NVIDIA GeForce RTX 5060，PyTorch 2.13.0+cu130，CUDA 13.0

## 1. 阶段结论

本阶段将 NanoInfer 从“MiniMind/synthetic workload 上可审计的 MHA 推理 Runtime”扩展为
“能够严格加载并正确运行主流 Hugging Face Qwen checkpoint 的 Reference Runtime”。

完成内容包括：

1. Hugging Face `config.json` 解析和模型语义适配；
2. 单文件、分片 safetensors 加载和路径安全检查；
3. tokenizer 与 chat template 接口；
4. Llama/Qwen split weights 到 NanoInfer canonical weights 的显式转换；
5. MHA、GQA、MQA、QKV bias、显式 `head_dim`、Q/K Norm 和 HF RoPE；
6. FP32、FP16、BF16 Runtime dtype 支持与 CUDA fallback；
7. Greedy、Temperature、Top-K、Top-P、Repetition Penalty、多 EOS、Stop sequence；
8. Qwen2.5-0.5B、Qwen3-0.6B 的 Transformers Full-Prefix/Cached Oracle；
9. 普通和 `CUDA_LAUNCH_BLOCKING=1` 服务器回归；
10. 工程 Roadmap、个人学习计划、README、状态与实测 Artifact 同步。

最终结果：

- Qwen2.5-0.5B、Qwen3-0.6B 的 FP32 Prefill/Decode 均满足 `max error <= 5e-5`；
- 两款模型在 FP32/BF16 下的下一 token argmax 均与 Transformers 一致；
- 最终服务器阻塞回归 `93/93` 通过；
- checkpoint 未进入 Git，只保留资产哈希、验证脚本和结构化 JSON 结果；
- M1、M2 工程门禁完成，下一工程阶段为 M3 Paged KV Cache。

这是一轮兼容性、正确性和架构语义优化，不宣称已经完成真实 Qwen 性能优化。

## 2. 优化前状态与问题

### 2.1 原有能力

优化前 NanoInfer 已具备：

- MiniMind canonical adapter 和 transactional strict loader；
- Full-Prefix、Prefill、单 token Decode；
- 固定 Slot 连续 KV Cache；
- Greedy Generation；
- fused RoPE+KV append、RMSNorm、SwiGLU、Add+RMSNorm CUDA FP16 快路径；
- MiniMind 外部 Oracle、性能基准和 Compute Sanitizer 证据。

原有主负载中，Cached TPOT P50 已从 `7.200 ms` 降至 `1.467 ms`。但该结果使用
MiniMind 结构和 synthetic token IDs，不能证明主流 HF checkpoint 兼容。

### 2.2 阻塞真实模型的结构问题

原模型将 Q/K/V 投影固定为：

```text
qkv_proj: C → 3C
Q/K/V: [B, H, T, C/H]
Hq == Hkv
```

这只适用于标准 MHA。目标模型的实际语义是：

| 模型 | C | Hq | Hkv | head_dim | 额外语义 |
|---|---:|---:|---:|---:|---|
| Qwen2.5-0.5B | 896 | 14 | 2 | 64 | Q/K/V bias |
| Qwen3-0.6B | 1024 | 16 | 8 | 128 | Q/K Norm |

Qwen3 的 Query projection size 为 `16 × 128 = 2048`，并不等于 hidden size
`1024`。因此只读取 `config.json`、仍然构建 `3C` 投影会产生错误 shape，不能称为
支持 Qwen。

此外还有以下差异：

- HF checkpoint 分开保存 `q_proj/k_proj/v_proj` 和 `gate_proj/up_proj`；
- Qwen2 的旧版 `config.json` 可能不显式写 `attention_bias`，但官方实现使用 bias；
- Qwen/Llama 使用 half-rotation RoPE，原 MiniMind 路径使用 interleaved rotation；
- Qwen checkpoint 主要使用 BF16；
- tied embedding 的 safetensors 文件可能只保存 embedding，不重复保存 `lm_head`；
- 原 Generation 只有 argmax，无法覆盖真实 Serving 的采样需求。

## 3. 总体设计

```mermaid
flowchart LR
    A["HF model directory"] --> B["config.json adapter"]
    A --> C["safetensors discovery"]
    A --> D["AutoTokenizer wrapper"]
    B --> E["ModelConfig"]
    E --> F["GQA/MQA-aware NanoInferModel"]
    C --> G["Llama/Qwen weight adapter"]
    G --> H["Canonical fused state"]
    H --> I["Transactional strict loader"]
    I --> F
    D --> J["Real token IDs"]
    J --> K["Full-Prefix / Prefill / Decode"]
    F --> K
    K --> L["Sampling policy"]
    K --> M["Transformers Oracle"]
```

设计原则：

1. 外部格式与内部执行语义分离；
2. 不依据 tensor shape 猜模型结构，所有变换由 Config 驱动；
3. 权重加载先完整校验，再一次性写入目标模型；
4. GQA Cache 始终存储 Hkv，不为了计算方便把 K/V 永久复制成 Hq；
5. CUDA 快路径不支持某个组合时显式 fallback，不错误复用旧 Kernel；
6. FP32 作为结构正确性 Oracle，BF16 用于真实 dtype 执行和 greedy 一致性验证；
7. 功能正确和性能最优是两个独立门禁。

## 4. 已完成任务清单

| 任务 | 实现结果 | 主要证据 | 状态 |
|---|---|---|---|
| HF Config | 支持 `llama/qwen2/qwen3`，保留 head/bias/norm/RoPE 语义 | `huggingface.py`、官方配置单测 | 已通过 |
| safetensors | 单文件、分片 index、重复 key、index mismatch、目录穿越检查 | safetensors 自包含测试 | 已通过 |
| tokenizer | 默认 local-only、`trust_remote_code=False`，支持 encode/decode/chat template | HF wrapper、真实 prompt | 已通过 |
| Weight Adapter | split QKV/Gate-Up concat、norm rename、tied head 补全 | Qwen3 synthetic adapter test、真实加载报告 | 已通过 |
| GQA/MQA | Hq/Hkv 分离、KV repeat 仅用于 attention、Cache 保留 Hkv | GQA/MQA Cached vs Full 测试 | 已通过 |
| Qwen2 语义 | QKV bias、GQA 14/2、HF RoPE | Qwen2.5 Oracle | 已通过 |
| Qwen3 语义 | 显式 head_dim=128、Q/K Norm、GQA 16/8 | Qwen3 Oracle | 已通过 |
| BF16 | CPU/CUDA 支持矩阵和 PyTorch fallback | 两款 Qwen BF16 报告 | 已通过 |
| Sampling | Temperature、Top-K、Top-P、Repetition、多 EOS、Stop、Seed | Sampling 单元和状态机测试 | 已通过 |
| 回归 | MiniMind、CPU/CUDA、Eager/SDPA、CUDA operators | 最终 93/93 blocking test | 已通过 |
| 文档/计划 | Roadmap、学习计划、README、状态、实测报告 | `docs/` 与正式学习入口 | 已同步 |

## 5. 核心实现说明

### 5.1 Config 从“字段集合”升级为“模型语义合同”

`ModelConfig` 新增：

- `attention_head_dim`：允许 head dimension 与 `C/Hq` 不同；
- `attention_bias`：控制 fused QKV projection 是否带 bias；
- `qk_norm`：控制每个 Attention 层的 Query/Key RMSNorm；
- `rope_style`：区分 `interleaved` 与 `half` rotation；
- `query_projection_size = Hq × D`；
- `key_value_projection_size = Hkv × D`。

新的 fused projection shape 为：

```text
qkv_out = Hq × D + 2 × Hkv × D
qkv_proj.weight = [qkv_out, C]
```

这同时覆盖：

- MHA：`Hq == Hkv`；
- GQA：`1 < Hkv < Hq`；
- MQA：`Hkv == 1`；
- Qwen3：`Hq × D != C`。

### 5.2 GQA/MQA 执行与 KV Cache

Q、K、V 分别 reshape 为：

```text
Q: [B, Hq,  T, D]
K: [B, Hkv, T, D]
V: [B, Hkv, T, D]
```

KV Cache 继续使用：

```text
[layers, slots, Hkv, Tmax, D]
```

进入 eager/SDPA attention 前，K/V 才按 `Hq/Hkv` 分组复制。这保证 Cache 的物理
占用与模型真实 Hkv 一致。相对于将 K/V 错误存成 Hq：

- Qwen2.5 的 KV head storage 为 `2/14 = 1/7`；
- Qwen3 的 KV head storage 为 `8/16 = 1/2`。

这是结构层面的容量收益，不是本阶段新增的实测显存 Benchmark 结论。

### 5.3 Qwen2/Qwen3 特殊语义

Qwen2.5：

- Config 使用 `Hq=14, Hkv=2, D=64`；
- 官方 Q/K/V projection 带 bias；
- Adapter 将三组 weight 和三组 bias 分别 concat；
- output projection 输入仍为 `Hq × D = 896`。

Qwen3：

- Config 显式使用 `D=128`；
- Query projection 为 `2048`，KV projection 分别为 `1024`；
- Q、K 在 RoPE 前分别执行 head-dimension RMSNorm；
- Adapter 加载每层 `q_norm.weight/k_norm.weight`。

### 5.4 两种 RoPE layout

原 MiniMind 路径：

```text
[x0, x1, x2, x3] → pair (x0,x1), (x2,x3)
```

HF Qwen/Llama 路径：

```text
[first_half, second_half] → [-second_half, first_half]
```

两种方式使用相同频率公式，但旋转维度配对不同，不能混用。Config 明确记录
`rope_style`，HF Adapter 选择 `half`，MiniMind 默认保留 `interleaved`。

原 fused RoPE+KV CUDA Kernel 只对 interleaved MHA FP16 生效。Qwen 的 GQA/BF16/
half-RoPE 自动走 reference fallback，确保正确性。

### 5.5 HF Weight Adapter 与 Strict Loader

典型变换：

```text
q_proj.weight + k_proj.weight + v_proj.weight
  → attention.qkv_proj.weight

gate_proj.weight + up_proj.weight
  → mlp.gate_up_proj.weight
```

Adapter 只做显式 rename/concat/tie，不做以下危险行为：

- 不根据 shape 猜 transpose；
- 不忽略未知权重；
- 不静默转换不允许的 dtype；
- 不在缺少 Q/K/V 任一分量时构造不完整 fused weight；
- 不允许 safetensors index 跳出模型目录。

Strict Loader 检查：missing、unexpected、collision、shape、dtype、tie。只有完整报告
通过后才准备全部目标 tensor，并跳过 tied storage 的重复 copy，因此失败不会留下部分
加载的模型。

### 5.6 Tokenizer 与资产安全边界

Tokenizer 默认：

```text
local_files_only=True
trust_remote_code=False
```

Runtime 暴露稳定的 `encode/decode/apply_chat_template` 接口，不让 Engine 依赖
Transformers tokenizer 的所有内部行为。EOS/PAD 等特殊 token 同时可从 HF Config 和
Tokenizer 获取，但进入 Generation 前必须形成明确的内部配置。

safetensors Loader 支持：

- 指定单个 `.safetensors`；
- 模型目录中的 `model.safetensors`；
- `model.safetensors.index.json` 声明的分片；
- 分片文件存在性、重复 tensor、index missing/unexpected 检查；
- absolute path 和 `../` 目录逃逸拒绝。

### 5.7 Sampling 策略

每一步的固定顺序：

```text
raw logits
  → repetition penalty
  → divide by temperature
  → top-k mask
  → top-p nucleus mask
  → softmax
  → multinomial
```

Repetition Penalty 对正负 logits 的处理不同：

```text
logit < 0: logit × penalty
logit ≥ 0: logit ÷ penalty
```

这样 penalty 大于 1 时会降低已出现 token 的相对概率，而不会错误地把负 logits 推向
零。`temperature=0` 保留 deterministic greedy；Top-K/Top-P 只有在 temperature 大于
零时允许启用，避免配置看似生效、实际仍走 argmax。

Generation 状态机还支持：

- 单 EOS 或多 EOS；
- 多 token Stop sequence 后缀匹配；
- finished row 使用 PAD 继续维持当前等长 Batch；
- `seed` 创建 device-local Generator；
- 无论正常结束还是 Decode 异常都释放 Cache Slot。

## 6. 真实模型验证

### 6.1 模型与环境

| 项目 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 |
| GPU memory | 8,546,353,152 bytes |
| PyTorch | 2.13.0+cu130 |
| CUDA runtime | 13.0 |
| Transformers | 4.57.6 |
| safetensors | 0.8.0 |
| ModelScope | 1.39.1 |

服务器到 Hugging Face 下载端点无响应，因此 checkpoint 从 Qwen 官方 ModelScope 仓库
下载。数值 Oracle 仍使用 Transformers 从本地目录加载。模型权重 SHA-256 已记录在
`HF_QWEN_VALIDATION.md`，避免来源和版本不可追踪。

### 6.2 验证链路

Prompt：`用一句话解释 KV Cache。`，共 6 tokens。

每个模型和 dtype 都执行：

1. tokenizer encode；
2. safetensors strict load；
3. NanoInfer Full-Prefix；
4. NanoInfer Cached Prefill；
5. Transformers Full-Prefix；
6. Oracle 下一 token；
7. NanoInfer Cached Decode；
8. NanoInfer extended Full-Prefix；
9. Transformers extended Full-Prefix；
10. 逐元素 max/mean error 与 argmax 检查。

### 6.3 FP32 正确性结果

| 模型 | tensors | Prefill vs HF max/mean | Cached Decode vs Full max/mean | Decode vs HF max/mean | Argmax |
|---|---:|---:|---:|---:|---|
| Qwen2.5-0.5B | 171 | `2.3842e-5 / 3.9212e-6` | `1.3828e-5 / 2.8330e-6` | `2.2888e-5 / 5.7644e-6` | equal |
| Qwen3-0.6B | 227 | `1.0490e-5 / 1.8504e-6` | `9.7752e-6 / 1.5712e-6` | `1.2398e-5 / 2.1067e-6` | equal |

两款模型的 Cached Prefill 与 NanoInfer Full-Prefix 在该输入上均为零误差。FP32 合同：

```text
max_abs_error  <= 5e-5
mean_abs_error <= 1e-5
argmax_equal   == true
```

全部通过，说明 weight mapping、GQA、RoPE、Q/K Norm、bias 和 Cache 语义正确。

### 6.4 BF16 结果与解释

| 模型 | Prefill vs HF max/mean | Cached Decode vs Full max/mean | Decode vs HF max/mean | Argmax |
|---|---:|---:|---:|---|
| Qwen2.5-0.5B | `0.25 / 0.03696` | `0.1875 / 0.03080` | `0.19531 / 0.03145` | equal |
| Qwen3-0.6B | `0.25 / 0.04150` | `0.15625 / 0.02586` | `0.25781 / 0.04909` | equal |

BF16 的绝对误差明显大于 FP32，因为 Full-Prefix、Cached Decode 和 Transformers 会
使用不同矩阵 shape 与 Attention 实现，低精度舍入会逐层累积。因此：

- FP32 用于证明结构正确；
- BF16 用于证明真实 dtype 可执行、结果有限且 greedy 决策一致；
- 不用 BF16 的逐元素误差冒充严格数学等价。

## 7. 回归测试结果

安装到服务器虚拟环境的新增依赖：

- `safetensors 0.8.0`；
- `transformers 4.57.6`；
- `modelscope 1.39.1`。

服务器虚拟环境：

```text
/home/asus/CUDA/CUDA1/cuda-llm-kernels/.venv
```

模型目录：

```text
/home/asus/CUDA/CUDA1/cuda-llm-kernels/models/Qwen2.5-0.5B
/home/asus/CUDA/CUDA1/cuda-llm-kernels/models/Qwen3-0.6B
```

最终回归：

```text
普通模式：92/92 通过（Sampling 完成时）
CUDA_LAUNCH_BLOCKING=1：93/93 通过（补充 MQA 后最终结果）
```

覆盖范围包括：

- 原 MiniMind CPU/CUDA FP32/FP16 Oracle；
- Eager/SDPA Full-Prefix 与 Cached 执行；
- 固定 Slot KV Cache 生命周期和异常恢复；
- 四类 CUDA operator 及 stream/opcheck；
- HF Config、safetensors、安全路径；
- Qwen/Llama Adapter；
- GQA 与 MQA Cached/Full 对齐；
- Sampling policy、Stop/EOS、Seed 和异常释放。

## 8. 主要代码与文档变更

| 文件 | 作用 |
|---|---|
| `src/nanoinfer/huggingface.py` | HF Config、tokenizer、safetensors 资产层 |
| `src/nanoinfer/config.py` | GQA/head_dim/bias/qk_norm/rope_style/BF16 语义 |
| `src/nanoinfer/model.py` | GQA/MQA projection、Q/K Norm、Attention 执行 |
| `src/nanoinfer/cache.py` | KV Cache 允许 Hq/Hkv 分离 |
| `src/nanoinfer/rope.py` | interleaved/half 两类 RoPE |
| `src/nanoinfer/ops.py` | GQA/half-RoPE reference append 与安全 CUDA fallback |
| `src/nanoinfer/weights.py` | Llama/Qwen Adapter 和 strict load 入口 |
| `src/nanoinfer/generation.py` | Sampling、EOS/Stop 和通用 `generate` API |
| `scripts/run_hf_validation.py` | 真实模型 Transformers Oracle |
| `tests/test_huggingface.py` | HF、GQA、MQA、Adapter、safetensors 测试 |
| `tests/test_sampling.py` | Sampling 与 Generation 状态机测试 |
| `artifacts/hf_qwen*.json` | 四份服务器结构化结果 |
| `docs/HF_QWEN_VALIDATION.md` | 资产、环境、哈希与误差解释 |
| `docs/ROADMAP.md` | 后续 Runtime/Serving 里程碑 |
| `docs/LEARNING_PLAN.md` | 运行→讲解→优化→检测→纠错→面试模板流程 |

## 9. 优化结果应该如何表述

本阶段可以准确表述为：

> 将 NanoInfer 从 MiniMind MHA reference runtime 扩展到真实 Hugging Face Qwen
> checkpoint，设计 Config 驱动的 Llama/Qwen Adapter 和 transactional strict
> loader，支持 GQA/MQA、QKV bias、显式 head_dim、Q/K Norm、HF RoPE、BF16 和完整
> Sampling；在 RTX 5060 上对齐 Qwen2.5-0.5B、Qwen3-0.6B 的 Transformers
> Full-Prefix/Cached logits，FP32 最大误差控制在 2.4e-5 内，并通过 93 项阻塞回归。

当前不能表述为：

- “实现了生产级 Qwen Serving”；
- “真实 Qwen 已达到最优性能”；
- “已经支持 Paged KV、Continuous Batching 或 CUDA Graph”；
- “性能超过 vLLM”；
- “BF16 与 Transformers 逐元素完全一致”。

## 10. 当前限制与下一优化点

### 10.1 当前限制

- KV Cache 仍是固定 Slot，Batch 内要求相同逻辑长度；
- 尚无 Paged KV、Request、Scheduler、Continuous Batching；
- 尚无 OpenAI API、Streaming、Cancellation、Metrics；
- Qwen GQA/BF16/half-RoPE 当前走 PyTorch fallback；
- 尚未对真实 Qwen workload 做 TPOT、TTFT、吞吐和显存 Profile；
- Stop 当前是 token sequence，字符串 Stop 需要 tokenizer/streaming 层维护增量文本边界。

### 10.2 下一阶段：M3 Paged KV

执行顺序：

```text
KVBlockPool
  → BlockAllocator
  → BlockTable
  → Request KV State
  → allocate/append/free/reuse
  → Prefill/Decode integration
  → fixed-slot shadow oracle
  → utilization/OOM/recovery
```

完成门禁：

1. Paged 与 Fixed-Slot 在相同 tokens/weights 下 logits 对齐；
2. 跨 block boundary 的 append 正确；
3. Request 完成和异常时 block 全部释放；
4. 容量不足不会造成泄漏或半提交状态；
5. block reuse 不暴露上一 Request 的逻辑内容；
6. 输出 KV utilization 和容量统计；
7. 服务器 CPU/CUDA、故障注入和阻塞回归通过。

Paged KV 通过后才进入 M4 Scheduler，随后是 Continuous Batching、CUDA Graph、
OpenAI Serving 和 Metrics，保持依赖顺序不偏航。

## 11. 复现命令

全量回归：

```bash
cd /home/asus/CUDA/CUDA1/cuda-llm-kernels/NanoInfer

CUDA_LAUNCH_BLOCKING=1 \
MINIMINDLAB_ROOT=/home/asus/CUDA/CUDA1/cuda-llm-kernels/MiniMindLab \
PYTHONPATH=src \
/home/asus/CUDA/CUDA1/cuda-llm-kernels/.venv/bin/python \
  -m unittest discover -s tests -q
```

Qwen2.5 FP32 Oracle：

```bash
PYTHONPATH=src \
/home/asus/CUDA/CUDA1/cuda-llm-kernels/.venv/bin/python \
  scripts/run_hf_validation.py \
  --model-path /home/asus/CUDA/CUDA1/cuda-llm-kernels/models/Qwen2.5-0.5B \
  --device cuda:0 --dtype float32 --max-sequence-length 64 \
  --output artifacts/hf_qwen25_validation_fp32.json
```

Qwen3 BF16 Oracle：

```bash
PYTHONPATH=src \
/home/asus/CUDA/CUDA1/cuda-llm-kernels/.venv/bin/python \
  scripts/run_hf_validation.py \
  --model-path /home/asus/CUDA/CUDA1/cuda-llm-kernels/models/Qwen3-0.6B \
  --device cuda:0 --dtype bfloat16 \
  --output artifacts/hf_qwen3_validation.json
```

## 12. 证据索引

- `docs/HF_QWEN_VALIDATION.md`：真实模型专项验证；
- `artifacts/hf_qwen25_validation.json`：Qwen2.5 BF16；
- `artifacts/hf_qwen25_validation_fp32.json`：Qwen2.5 FP32；
- `artifacts/hf_qwen3_validation.json`：Qwen3 BF16；
- `artifacts/hf_qwen3_validation_fp32.json`：Qwen3 FP32；
- `docs/ROADMAP.md`：后续工程路线；
- `docs/LEARNING_PLAN.md`：后续教学路线；
- `artifacts/day07_rmsnorm/optimization_summary.json`：此前 CUDA 优化结果；
- `artifacts/day07_final_shape_sweep/shape_sweep_summary.json`：此前 Shape Sweep。
