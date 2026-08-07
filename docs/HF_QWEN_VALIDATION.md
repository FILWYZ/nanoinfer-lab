# Hugging Face / Qwen 真实模型验证

验证日期：2026-08-07

## 目标

证明 NanoInfer 不只是读取 HF 文件，而是能忠实运行真实 Qwen checkpoint：

1. `config.json` 转换为内部不可变模型语义；
2. safetensors 权重严格加载；
3. tokenizer 产生真实 token IDs；
4. Full-Prefix、Cached Prefill、单 token Decode 与 Transformers 对齐；
5. 同时覆盖 Qwen2 的 GQA/QKV bias 和 Qwen3 的显式 head dimension/Q-K Norm。

目标模型：

- [Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B)
- [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)

服务器无法连接 Hugging Face 下载端点，因此模型文件从 Qwen 官方 ModelScope 仓库
下载；本地目录仍由 Hugging Face Transformers `from_pretrained(...,
local_files_only=True)` 加载并作为数值 Oracle。

## 环境

| 项目 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 |
| GPU memory | 8,546,353,152 bytes |
| PyTorch | 2.13.0+cu130 |
| CUDA runtime | 13.0 |
| Transformers | 4.57.6 |
| safetensors | 0.8.0 |
| ModelScope | 1.39.1 |

资产 SHA-256：

| 资产 | SHA-256 |
|---|---|
| Qwen2.5 config | `479dcf0c5286339e41ad3992cd08ae88a467c4187587936248e2b7c96283484b` |
| Qwen2.5 weights | `88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342` |
| Qwen3 config | `660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd` |
| Qwen3 weights | `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b` |

## FP32 正确性 Oracle

Prompt：`用一句话解释 KV Cache。`，token 数 `6`。

| 模型 | 加载 tensor | Prefill vs Transformers max/mean | Cached Decode vs Full max/mean | Decode vs Transformers max/mean | Argmax |
|---|---:|---:|---:|---:|---|
| Qwen2.5-0.5B | 171 | `2.3842e-5 / 3.9212e-6` | `1.3828e-5 / 2.8330e-6` | `2.2888e-5 / 5.7644e-6` | equal |
| Qwen3-0.6B | 227 | `1.0490e-5 / 1.8504e-6` | `9.7752e-6 / 1.5712e-6` | `1.2398e-5 / 2.1067e-6` | equal |

两款模型的 Cached Prefill 与 NanoInfer Full-Prefix 在该输入上均为 `0` 误差。FP32
合同为 max absolute error `<=5e-5`、mean absolute error `<=1e-5`，四份检查全部
通过。

## BF16 执行验证

| 模型 | Prefill vs Transformers max/mean | Cached Decode vs Full max/mean | Decode vs Transformers max/mean | Argmax |
|---|---:|---:|---:|---|
| Qwen2.5-0.5B | `0.25 / 0.03696` | `0.1875 / 0.03080` | `0.19531 / 0.03145` | equal |
| Qwen3-0.6B | `0.25 / 0.04150` | `0.15625 / 0.02586` | `0.25781 / 0.04909` | equal |

BF16 不用于证明逐元素高精度等价：Full-Prefix、Cached Decode 与 Transformers 会
选择不同 GEMM/Attention shape，低精度舍入会逐层累积。这里将 FP32 作为结构正确性
Oracle；BF16 作为真实 dtype 的执行、数值有限性与 greedy 一致性 Gate。

## 复现

```bash
cd NanoInfer
python -m pip install -e '.[hf]'

PYTHONPATH=src python scripts/run_hf_validation.py \
  --model-path /path/to/Qwen2.5-0.5B \
  --device cuda:0 --dtype float32 --max-sequence-length 64 \
  --output artifacts/hf_qwen25_validation_fp32.json

PYTHONPATH=src python scripts/run_hf_validation.py \
  --model-path /path/to/Qwen3-0.6B \
  --device cuda:0 --dtype bfloat16 \
  --output artifacts/hf_qwen3_validation.json
```

脚本失败时仍先写 JSON，并以非零状态退出。它同时检查：Transformers Prefill、
NanoInfer Cached Prefill、NanoInfer Cached Decode、NanoInfer Full-Prefix Decode、
Transformers Decode 和两次 argmax。

## 当前性能边界

HF GQA/BF16 已正确运行，但当前优化过的 fused RoPE+KV append 只覆盖
interleaved-RoPE MHA/FP16；Qwen 的 half-RoPE + GQA/BF16 走 PyTorch fallback。
这一区分是下一轮真实 Qwen Profile 的优化起点，不把“功能跑通”冒充“已经最优”。
