# NanoInfer Runtime Architecture（M0 历史基线）

> 本文记录固定 Slot 单请求阶段的架构。当前 Paged KV、Scheduler、Continuous Batching、
> CUDA Graph 和 Serving 架构请以根目录 README 与最终优化报告为准。

## 1. Design goals

NanoInfer 的目标是让 Decoder-only 推理中的数学语义、运行状态、权重合同和优化边界
都可以被单独验证。设计优先级为：

1. 正确性 Oracle 独立于优化实现；
2. 失败不能提交半完成状态；
3. 快路径必须保留明确 fallback；
4. 性能结论必须来自端到端 A/B，而不是仅凭 FLOPs 推断。

## 2. Startup path

```mermaid
flowchart LR
    A["Model metadata"] --> B["ModelConfig"]
    C["Runtime capacity"] --> D["RuntimeConfig"]
    B --> E["Support matrix"]
    D --> E
    F["External state dict"] --> G["Explicit adapter"]
    G --> H["Canonical tensors"]
    H --> I["Validate keys / shape / dtype / tie"]
    I --> J["Transactional copy"]
    E --> K["NanoInferModel"]
    J --> K
```

### Config contract

- `ModelConfig` 只描述数学结构；
- `RuntimeConfig` 描述 device、dtype、batch/sequence 容量与 Attention backend；
- “结构合法但暂不支持”与“非法配置”分别报告；
- 当前实现只接受 MHA 快路径，`Hq != Hkv` 会明确拒绝。

### Weight contract

外部权重先通过显式 Adapter 转成 canonical names。Strict Loader 在修改模型前检查：

- missing / unexpected keys；
- mapping collision；
- shape / dtype mismatch；
- floating dtype conversion policy；
- tied embedding / LM head 的对象共享与数值一致性。

只有全部检查成功后才统一复制；失败时模型参数保持原状。

## 3. Execution path

```mermaid
sequenceDiagram
    participant G as Generation
    participant E as Executor
    participant M as Model
    participant C as KV Cache

    G->>C: lease slots
    G->>E: prefill(prompt, slots)
    E->>M: forward_cached(prompt)
    M->>C: stage K/V for every layer
    M->>C: commit logical length
    E-->>G: first-token logits
    loop until EOS or token budget
        G->>E: decode(last token, slots)
        E->>M: single-token cached forward
        M->>C: stage + commit one token
        E-->>G: next-token logits
    end
    G->>C: release slots in finally
```

### Full-Prefix

完整序列每次重新计算，作为 Cached 路径的内部正确性基线。

### Prefill

输入 `[B,P]`，Cache slot 必须为空。模型为 prompt 计算所有层 K/V，并在全部层成功后
把逻辑长度从 `0` 提交到 `P`。

### Decode

输入固定为 `[B,1]`，只计算一个新 token 的 Q/K/V。新 K/V 写入
`past_length`，Attention 读取 `[0:past_length+1]`。

### Generation

Generation 负责 Greedy argmax、EOS/PAD、真实长度和 finish reason，并保证异常路径
也在 `finally` 中释放 slot。

## 4. KV Cache ownership

K 和 V 分别预分配为：

```text
[layers, slots, Hkv, max_sequence_length, head_dim]
```

`KVCacheStorage` 拥有物理 Tensor、slot lease 状态与逻辑长度；Model 只能按层写入；
Generation 只能租用和释放 slot。

### Physical stage, logical commit

```text
logical length = P
       ↓
every layer writes physical [P:P+T]
       ↓
all layers succeed
       ↓
commit logical length P -> P+T
```

中途失败时，物理区域可能含有未提交数据，但正常读取路径仍只看到原逻辑长度。下一次
重试会覆盖同一物理区域。

### Zero-copy reads

- 连续 slot：`narrow` 产生共享 storage view；
- 非连续 slot：先裁剪有效 token 范围，再 `index_select`；
- slot/position metadata 在初始化时预建，Decode 热路径复用 view。

## 5. CUDA integration

```text
Python contract and fallback
        ↓
PyTorch Dispatcher schema
        ↓
FakeTensor metadata
        ↓
C++ device / dtype / shape / layout validation
        ↓
CUDA kernel on PyTorch current stream
```

| Operator | Fusion boundary | Main removed overhead |
|---|---|---|
| RoPE + KV append | rotate Q/K and write K/V cache | rotated-K temporary, K/V concat/copy |
| RMSNorm | FP32 reduction + FP16 output | multi-op eager chain |
| SwiGLU | SiLU(gate) × up | intermediate activation and launch |
| Add + RMSNorm | residual add + normalization | residual add launch and reread |

CUDA 入口使用 `CUDAGuard` 和 PyTorch current stream；不满足 CUDA FP16/layout 条件时
回退到 Reference 实现。

## 6. Deferred residual scheduling

对相邻层：

```text
x_(l+1) = h_l + mlp_l
next_input = RMSNorm(x_(l+1))
```

最终实现暂存 `h_l` 与 `mlp_l`，由下一层的 Add+RMSNorm 一次消费。这样删除普通
residual add kernel，同时保持 FP16 residual sum 的舍入顺序。该路径可通过
`NANOINFER_DISABLE_DEFERRED_RESIDUAL=1` 关闭。

## 7. Component ownership

| Component | Owns | Does not own |
|---|---|---|
| `ModelConfig` | immutable architecture metadata | request/cache state |
| Weight adapter/loader | mapping and load report | serving lifecycle |
| `NanoInferModel` | parameters and tensor math | request queue |
| `ReferenceExecutor` | execution API and input contract | scheduling policy |
| `KVCacheStorage` | physical cache, slots, logical lengths | model weights |
| Generation | token loop and finish semantics | shared cache allocation policy |
| CUDA ops | validated fast path | silent shape/dtype guessing |

## 8. Current scope boundary

NanoInfer 当前没有 Request Scheduler、网络 API、mixed-length continuous batching、
Paged KV Cache、GQA/MQA、量化、CUDA Graph 或多 GPU。接口保留了继续演进所需的
所有权边界，但文档不把 Roadmap 写成已实现能力。
