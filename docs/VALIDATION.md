# Validation and Reproduction（M0 历史基线）

> 本文保留早期单请求验证合同。当前 Paged KV、Serving、Online Benchmark 和 M12 门禁请同时
> 参考各阶段报告与最终优化报告。

## 1. Validation matrix

| Layer | Coverage |
|---|---|
| Config | field types, ranges, structure, support matrix |
| Strict Loader | keys, shape, dtype, tie, collision, transactional failure |
| Reference Model | CPU/CUDA, FP32/FP16, eager/SDPA, MiniMind Oracle |
| KV Cache | lease/release, capacity, view/gather, stage/commit |
| Cached execution | Prefill/Decode logits against Full-Prefix step by step |
| Generation | EOS, PAD, length, finish reason, exception cleanup |
| CUDA operators | shapes, strides, zeros, current stream, FakeTensor/opcheck |
| Performance | raw samples, P50/P95, paired A/B, multi-shape sweep |

Recorded RTX 5060 results:

- normal full suite: `73/73 passed`;
- `CUDA_LAUNCH_BLOCKING=1`: `73/73 passed`;
- Compute Sanitizer memcheck: `21/21 operator tests passed`, `0 errors`.

The compact evidence summary is committed at
[optimization_summary.json](../artifacts/day07_rmsnorm/optimization_summary.json).

## 2. Environment

The recorded environment was:

| Item | Value |
|---|---|
| OS | Linux / WSL |
| GPU | NVIDIA GeForce RTX 5060 |
| Python | 3.12.3 |
| PyTorch | 2.13.0+cu130 |
| PyTorch CUDA | 13.0 |
| nvcc | CUDA 13.3 |
| CUDA architecture | `sm_120` |

CUDA 13.3 nvcc with PyTorch cu130 emits a minor-version mismatch warning in this recorded
environment. Build, tests and execution succeeded; a production setup should prefer an officially
matched toolchain.

## 3. Install

```bash
cd NanoInfer
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel ninja

# Install a torch build that matches the local CPU/CUDA environment first.
python -m pip install -e .
```

## 4. Self-contained test suite

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

If `MINIMINDLAB_ROOT` is not configured, the three external Oracle integration modules are skipped
with an explicit reason. All self-contained Config, Loader, Cache, Comparison and Benchmark tests
remain runnable.

## 5. MiniMind Oracle integration

Clone or place the compatible MiniMindLab project separately, then provide its root:

```bash
export MINIMINDLAB_ROOT=/path/to/MiniMindLab
PYTHONPATH=src python -m unittest discover -s tests -v
```

The Oracle is used only for correctness comparison and is not vendored into this repository.

## 6. Build the CUDA extension

```bash
export TORCH_CUDA_ARCH_LIST=12.0
export MAX_JOBS=4
python setup_cuda.py build_ext --inplace
```

Change `TORCH_CUDA_ARCH_LIST` for other GPU architectures.

## 7. Blocking regression

```bash
CUDA_LAUNCH_BLOCKING=1 \
MINIMINDLAB_ROOT=/path/to/MiniMindLab \
PYTHONPATH=src \
python -m unittest discover -s tests -v
```

## 8. Compute Sanitizer

```bash
PYTHONPATH=src compute-sanitizer \
  --tool memcheck \
  --error-exitcode=99 \
  python -m unittest -v tests/test_ops.py
```

## 9. Reproduce the main benchmark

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

## 10. Shape Sweep and Profiler

```bash
PYTHONPATH=src python scripts/run_end_to_end_shape_sweep.py \
  --output-dir artifacts/reproduction_shape_sweep \
  --warmup-runs 2 \
  --measured-runs 5
```

```bash
PYTHONPATH=src python scripts/profile_cached_decode.py \
  --profile-steps 8 \
  --trace artifacts/reproduction_trace.json \
  --summary artifacts/reproduction_profile_summary.json
```

Profiler traces are intentionally not committed because they are large. The repository keeps the
small profile summaries and performance JSON needed to audit the published claims.
