# 开发备注（quantum-mnist）

> Status: active | Authority: ai-derived

主 `README.md` 与 `docs/README.md` 面向仓库读者；本文件记录离线复现环境与常见依赖问题。不包含宿主机绝对路径或凭证。

## 已验证的环境组合

| 项 | 值 |
| --- | --- |
| Python | 3.11+（Linux / macOS / Windows CPU 验证，测试基线 3.13） |
| PennyLane | 0.45.1 |
| torch / torchvision | 2.15.0 / 0.29.2（CPU 版） |
| numpy / scipy / scikit-learn | 2.x / 1.18.1 / 1.9.1 |
| 模拟器 | `default.qubit`（解析 `backprop`）与 `default.mixed`（含噪密度矩阵），无真机 |

## 1. PyTorch CPU 源与依赖安装

若默认镜像缺少 CPU wheel，优先显式从官方 PyTorch CPU 源安装 `torch` / `torchvision`，再以 editable 模式安装本仓库及开发依赖：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -e ".[dev]"
```

`torch` 与 `torchvision` 版本强绑定，安装前可用 `pip install --dry-run torchvision` 确认不会降级或冲突。

## 2. MNIST 离线 IDX 数据源

若 `torchvision` 自动下载 MNIST 超时，可手动从公共镜像补齐 4 个 gzip 文件并解压至仓库相对目录 `data/MNIST/raw/`：

| 文件（解压后） | gzip 原始大小 |
| --- | --- |
| `train-images-idx3-ubyte` | 9912422 |
| `train-labels-idx1-ubyte` | 28881 |
| `t10k-images-idx3-ubyte` | 1648877 |
| `t10k-labels-idx1-ubyte` | 4542 |

可用镜像：`https://storage.googleapis.com/cvdf-datasets/mnist/`、`https://ossci-datasets.s3.amazonaws.com/mnist/`。

`qml_lab/data.py` 的 `idx` 数据源直接读取本地 4 个 IDX 文件，完全离线；`auto` 回退链为 **idx → torchvision → openml → synthetic**。正式实验一律使用 `--data-source idx`（真实 MNIST），`synthetic` 仅用于离线 `--quick` 冒烟测试并在 `meta.note` 中标注。

## 3. 复现检查清单

```bash
# 1. 离线单元测试、数学不变量与代码规范
ruff check .
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -v
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python tests/smoke_test.py

# 2. 快速离线冒烟（仅写 results/，不覆盖 docs/）
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python experiments/benchmark_three_regimes.py --quick
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python experiments/benchmark_hardware_topology.py --quick

# 3. 正式基准（真实 MNIST IDX）
.venv/bin/python experiments/benchmark_three_regimes.py --data-source idx --workers 5 --archive docs/three_regimes_metrics.json
.venv/bin/python experiments/benchmark_hardware_topology.py --data-source idx --workers 20 --archive docs/hardware_topology_metrics.json
```

冒烟与数学不变量测试全程离线、不下载 MNIST。升级 PennyLane 大版本时，需重点复核 `qml.qnn.TorchLayer` 的 batch broadcasting、dtype（float64 → float32）与 `default.mixed` 海森堡对偶误差 `< 1e-10`。
