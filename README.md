# 基于个性化隐私保护的安全联邦学习

[English](README_EN.md)

本项目用单文件 PyTorch 仿真实现 CIFAR-10 联邦学习，组合客户端级差分隐私、分层 Top-k 更新压缩与个性化本地微调，并提供 FedAvg、单独压缩、单独 DP 和组合方案四组可复现实验。代码不依赖 FedML，可在 Windows + CPU 环境运行。

## 方法简介

- **FedAvg 基线**：各客户端接收同一全局模型，本地训练后上传模型状态更新，服务端按客户端等权平均。
- **分层 Top-k**：按各层更新的 L2 范数占比分配保留预算，逐层保留绝对值最大的元素，并用误差反馈保存未上传部分。
- **客户端级 DP**：对客户端整体更新进行全局 L2 裁剪，在等权聚合后加入高斯噪声，并使用代码中的 RDP 近似公式估计隐私预算。
- **个性化微调**：联邦训练结束后，各客户端从同一全局模型出发，在本地数据上继续训练，不再聚合，并分别评估性能分布。

当前实现顺序为“本地训练 → 更新裁剪 → 分层 Top-k → 等权聚合 → 聚合结果加噪”。DP 保护粒度是客户端，不是样本；通信量由公式估算，不是真实网络测量。

## 仓库结构

```text
personalized-dp-fl/
├── federated_experiment.py
├── requirements.txt
├── README.md
├── README_EN.md
└── LICENSE
```

## 环境依赖

- Windows 10/11，其他可运行 PyTorch 的系统亦可
- Python 3.15
- PyTorch 2.15.0+cpu
- torchvision 0.29.2
- NumPy、Matplotlib、PyArrow、Pillow

在项目目录执行：

```powershell
py -3.15 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

若执行策略阻止激活虚拟环境，可直接使用 `.\.venv\Scripts\python.exe` 代替后续命令中的 `python`，无需修改系统执行策略。

## 数据准备

脚本使用 CIFAR-10。首次运行会从 Hugging Face 镜像下载训练集和测试集 Parquet 文件，解析后在 `data/cifar10.npz` 建立缓存；后续运行优先读取该缓存。默认数据目录为 `data`，可通过 `--data-root` 修改。也可提前放置包含 `x_train`、`y_train`、`x_test`、`y_test` 四个数组的 `cifar10.npz`，从而跳过下载。

## 复现实验

快速检查完整流程：

```powershell
python federated_experiment.py --mode quick
```

分别运行四组完整实验：

```powershell
python federated_experiment.py --mode full --configs fedavg --out results/fedavg
python federated_experiment.py --mode full --configs tp --out results/topk
python federated_experiment.py --mode full --configs dp --out results/dp
python federated_experiment.py --mode full --configs ours --out results/ours
```

一次运行全部方案：

```powershell
python federated_experiment.py --mode full --configs fedavg,tp,dp,ours --out results/all
```

quick 模式默认使用 5 轮、2000 条全局测试子样本，并将每客户端训练子采样上限设为 `2000 // clients`；full 模式默认 30 轮且不自动子采样。可用 `--rounds`、`--clients`、`--alpha`、`--batch-size`、`--lr`、`--clip-norm` 和 `--seed` 等参数调整设置。主流程中的压缩率固定为 0.5，噪声乘子固定为 1.0。

## 输出与结果示例

每组实验输出 `summary.csv`、`raw_results.json` 和 `accuracy_curve.png`；启用个性化的方案还输出 `per_client_acc.png`。汇总字段包括最终与最优准确率、`epsilon`、通信压缩比、估算总通信量，以及个性化客户端准确率均值、方差和极差。

项目任务卡中的已有记录可作为结果字段示例：FedAvg 在 20 轮、8 客户端、单机 CPU 设置下记录准确率为 77.70%；客户端级 DP 记录 `ε=13.232`；压缩率 0.5 时估算上传通信量降低 50%。这些记录不是本仓库在新环境中的自动复跑结果，也不代表四组完整对照已经完成；复现结果以实际生成文件为准。

## 方法学边界

1. 本地训练使用普通 SGD，没有逐样本梯度裁剪或样本级加噪，因此不得表述为样本级 DP-SGD。
2. 当前聚合按客户端等权平均，不按本地样本量加权。
3. 压缩对象是模型状态更新；通信统计假设每个非零元素使用 2 字节数值和 2 字节索引，不包含模型下发、协议开销、重传或网络时延。
4. RDP 隐私会计为代码实现的近似估计，`δ` 默认取 `1e-5`。

## License

本项目采用 [MIT License](LICENSE)。
