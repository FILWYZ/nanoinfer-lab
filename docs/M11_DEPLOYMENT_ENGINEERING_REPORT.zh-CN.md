# M11 部署工程优化报告

## 1. 为什么选择这一阶段

M7-M10 已证明 NanoInfer 能在 RTX 5060 上提供 OpenAI API、SSE、请求治理、指标和在线
Benchmark，但此前仍依赖人工激活虚拟环境并拼接命令。功能正确不等于可交付：环境漂移、
CUDA 扩展编译差异、模型路径和监控配置都可能让另一台机器无法复现。因此路线中的下一项
不是继续写 kernel，而是把现有运行时固化为可审计部署单元。

## 2. 判断指标与完成门禁

本阶段不以 Tokens/s 为主指标，而以可重复性和安全性为门禁：

1. 构建环境与运行环境隔离；
2. 服务、Prometheus、Grafana 可由一个 Compose 文件描述；
3. 模型只读挂载，容器非 root、根文件系统只读；
4. 所有 bind source、scrape target、dashboard provisioning 可自动检查；
5. CPU CI 与可选 CUDA self-hosted CI 职责分离；
6. 必须如实记录 Docker 实机验收状态。

## 3. 优化方案与步骤

### 3.1 多阶段 GPU 镜像

Builder 固定 NVIDIA CUDA `13.1.2-devel-ubuntu24.04` 和 PyTorch cu130，按
`TORCH_CUDA_ARCH_LIST` 编译扩展 wheel；Runtime 使用对应 `runtime` 镜像，只复制 venv
与启动脚本。默认 `12.0` 对应 RTX 5060。

### 3.2 Compose 服务拓扑

`nanoinfer` 暴露 8000 并提供 health check；Prometheus 只有在推理服务 healthy 后启动，
从 `nanoinfer:8000` 拉取指标；Grafana 自动载入 datasource 和 9 面板 dashboard。
所有容量、超时、Graph 模式和端口均由 `.env` 管理。

### 3.3 安全与运维边界

运行容器使用非 root UID 10001、只读根文件系统、临时 `/tmp`，模型只读挂载。
镜像标签固定到三段版本号，不使用浮动 `latest`。健康检查同时存在于镜像与 Compose。

### 3.4 CI

公共 GitHub Runner 执行 Ruff、compileall、部署契约和 CPU-compatible suite；真实 CUDA
测试只允许手工触发 self-hosted CUDA Runner，并保留 `CUDA_LAUNCH_BLOCKING=1` 门禁。

## 4. 优化结果

- 已形成 Dockerfile、Compose、环境模板、Prometheus/Grafana provisioning 和部署手册；
- 部署契约测试覆盖三服务依赖、GPU 声明、bind source、指标目标、dashboard 和镜像固定；
- RTX 5060 WSL 上部署静态契约通过，GPU/PyTorch 环境被写入 JSON Artifact；
- 服务器缺少 Docker Engine/Compose，且无免密 sudo，因此 live image build 与三服务启动
  明确标记为外部门禁，而不是虚报通过。

## 5. 原理

多阶段构建把“编译时依赖”从“运行时依赖”中剥离，减少攻击面和环境变量。不可变镜像负责
代码与依赖，read-only volume 负责模型，`.env` 负责运行参数，三者分离后，同一个镜像能在
不同模型和容量配置间复用。Health-based dependency 只保证启动顺序与存活性；真正的正确性
仍由 API、指标与生成测试验证，所以不能用 `container started` 代替端到端验收。

## 6. 下一步

M10 在线 Profile 表明 20 req/s 下每轮平均形成约 5.67 个 exact-context Decode group，导致
CUDA Graph 虽无 fallback，组间仍被串行执行。下一阶段因此实现 Ragged Paged Decode：让
不同 logical length 的请求共享静态 context bucket，以每行 position/expected start 保持
正确性，目标是减少每轮 Graph replay 数并改善高并发 TPOT。部署 live gate 将在获得 Docker
宿主环境后回补。
