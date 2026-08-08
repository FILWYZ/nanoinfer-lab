# syntax=docker/dockerfile:1.7

ARG CUDA_VERSION=13.1.2
ARG UBUNTU_VERSION=24.04

FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION} AS builder

ARG TORCH_VERSION=2.13.0
ARG TORCH_CUDA_INDEX=https://download.pytorch.org/whl/cu130
ARG CUDA_ARCH_LIST=12.0

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TORCH_CUDA_ARCH_LIST=${CUDA_ARCH_LIST} \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:${PATH}

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        g++ \
        ninja-build \
        python3.12 \
        python3.12-dev \
        python3.12-venv \
    && python3.12 -m venv /opt/venv \
    && pip install --no-cache-dir --upgrade pip setuptools wheel \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY pyproject.toml setup_cuda.py ./
COPY src ./src
COPY csrc ./csrc

RUN pip install --no-cache-dir \
        --index-url ${TORCH_CUDA_INDEX} \
        torch==${TORCH_VERSION} \
    && pip install --no-cache-dir ".[hf,serve]" ninja \
    && python setup_cuda.py bdist_wheel \
    && pip install --no-cache-dir --force-reinstall --no-deps \
        dist/nanoinfer_cuda-*.whl

FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION} AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:${PATH} \
    HF_HUB_OFFLINE=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        python3.12 \
    && groupadd --gid 10001 nanoinfer \
    && useradd --uid 10001 --gid nanoinfer --create-home nanoinfer \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/venv /opt/venv
COPY scripts/serve_openai.py /opt/nanoinfer/serve_openai.py

USER nanoinfer
WORKDIR /opt/nanoinfer

EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=90s --retries=6 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)" || exit 1

ENTRYPOINT ["python", "/opt/nanoinfer/serve_openai.py"]
CMD ["--model-path", "/models/model", "--model-id", "nanoinfer", "--host", "0.0.0.0", "--port", "8000", "--device", "cuda:0", "--dtype", "bfloat16", "--graph-mode", "auto"]
