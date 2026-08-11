# NanoInfer 容器化部署

## 前置条件

- Linux x86_64；
- NVIDIA Driver 能支持 CUDA 13.x；
- Docker Engine、Docker Compose v2、NVIDIA Container Toolkit；
- 本地 Hugging Face Qwen2.5/Qwen3 模型目录。

RTX 5060 的默认编译架构为 `12.0`。其他 GPU 必须通过
`NANOINFER_CUDA_ARCH_LIST` 写入真实 Compute Capability。

## 一键启动

```bash
cd nanoinfer-lab
cp configs/serving.env.example .env
# 修改 .env 中 NANOINFER_MODEL_DIR 和 Grafana 密码
docker compose build nanoinfer
docker compose up -d
docker compose ps
```

服务入口：

- NanoInfer health：`http://127.0.0.1:8000/health`
- OpenAI models：`http://127.0.0.1:8000/v1/models`
- Prometheus：`http://127.0.0.1:9090`
- Grafana：`http://127.0.0.1:3000`

快速验证：

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/metrics | head
docker compose logs --tail=100 nanoinfer
```

## 设计约束

- Dockerfile 使用 CUDA devel/runtime 多阶段构建，编译工具链不进入运行镜像；
- CUDA Extension 在 builder 中生成 wheel，再安装到 runtime venv；
- 模型以只读 bind mount 注入，不复制进镜像；
- 服务以 UID/GID `10001` 非 root 用户运行，根文件系统只读；
- Prometheus 必须等待 NanoInfer health check；Grafana datasource/dashboard 自动 provisioning；
- 镜像使用完整版本号，避免 `latest` 带来的不可重复部署；
- `.env` 只保存宿主机配置，禁止提交真实密码与模型路径。

## CI 分层

GitHub Actions 默认运行 Ruff、Python compile、部署契约和 CPU suite。CUDA job 只在
`workflow_dispatch` 时运行，并要求带 `self-hosted, linux, x64, cuda` 标签的 Runner，
避免把没有 GPU 的公共 Runner 伪装成 CUDA 验证环境。

## 当前实机门禁

RTX 5060 WSL 已完成 Python/CUDA 直接运行、Serving、Metrics 和在线基准。但该 WSL
没有 Docker Engine/Compose，且当前账户没有免密 sudo，所以尚不能声称镜像构建与
Compose 三服务启动已经实测。具备 Docker 宿主机后，必须执行上方“一键启动”和
“快速验证”，并把 `docker compose ps`、health、metrics 结果留档后才能关闭此门禁。
