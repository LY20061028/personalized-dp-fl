# 个性化隐私保护的安全联邦学习

单文件 PyTorch 实现的联邦学习仿真，组合**客户端级差分隐私**、**分层 Top-k 梯度压缩**与**本地个性化微调**，可在 Windows/Linux + CPU 环境直接运行，不依赖 FedML 等联邦框架。

## 方法简介

- **FedAvg 基线**：各客户端接收同一全局模型，本地训练若干 epoch 后上传模型更新，服务端按客户端本地样本量加权聚合。
- **分层 Top-k 压缩**：以“压缩率 × 总参数量”为硬性总预算，按各层更新的 L2 范数占比分配保留数，层内保留绝对值最大的元素，未上传部分通过误差反馈累积到下一轮。
- **客户端级 DP**：对客户端整体更新做全局 L2 裁剪（阈值 `C`），加权聚合后按 `σ · C · max_weight` 的尺度注入高斯噪声，隐私预算用 RDP 组合给出 (ε, δ)-DP 的近似上界（δ = 1e-5）。
- **个性化微调**：联邦训练结束后，各客户端从同一全局模型出发在本地数据上继续训练，不再聚合，并分别评估性能分布。

训练流程为：本地训练 → 更新裁剪 → 分层 Top-k → 按样本量加权聚合 → 聚合结果加噪。

## 仓库结构

```
.
├── federated_experiment.py   # 主脚本：四个方案的完整实现
├── requirements.txt          # 依赖清单
├── README.md                 # 中文说明
├── README_EN.md              # English README
└── LICENSE                   # MIT
```

## 环境依赖

- Python 3.10 及以上（开发环境为 3.15）
- PyTorch（CPU 版即可，无需 GPU）
- torchvision、NumPy、Matplotlib、PyArrow、Pillow

```bash
python -m venv .venv
# Windows: .\.venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

国内网络可加镜像：`-i https://mirrors.ustc.edu.cn/pypi/simple/`。

## 数据准备

脚本使用 CIFAR-10。首次运行会从 Hugging Face 镜像下载 Parquet 文件，解析后缓存为 `data/cifar10.npz`，之后直接读取缓存。也可自行放置包含 `x_train`、`y_train`、`x_test`、`y_test` 四个数组的 `cifar10.npz`，跳过下载。

## 快速开始

```bash
# 冒烟测试：5 轮、小样本，约几分钟，用于确认环境可用
python federated_experiment.py --mode quick

# 完整运行四个方案
python federated_experiment.py --mode full --configs fedavg,tp,dp,ours --out results/all

# 只跑本方案，σ=0.05，12 轮
python federated_experiment.py --mode full --rounds 12 --configs ours --dp-sigma 0.05 --out results/ours_s005
```

主要参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--clients` | 8 | 参与方数量 |
| `--alpha` | 0.5 | Dirichlet 划分参数，越小越 Non-IID |
| `--rounds` | quick 5 / full 30 | 通信轮次 |
| `--local-epochs` | 2 | 客户端本地训练 epoch |
| `--personal-epochs` | 2 | 个性化微调 epoch |
| `--lr` | 0.01 | SGD 学习率 |
| `--batch-size` | 64 | 批大小 |
| `--clip-norm` | 1.0 | 裁剪阈值 C |
| `--dp-sigma` | 1.0 | DP 噪声乘子 σ |
| `--seed` | 0 | 随机种子 |
| `--configs` | fedavg,tp,dp,ours | 选择要跑的方案 |
| `--out` | results | 结果目录 |
| `--log-file` | 空 | 另写一份 UTF-8 日志 |

## 输出

每个结果目录包含：

- `summary.csv`：最终/最优准确率、隐私预算 ε、压缩比、估算通信量、个性化后各客户端准确率的均值/方差/极差
- `raw_results.json`：逐轮准确率曲线与各客户端准确率
- `accuracy_curve.png`、`per_client_acc.png`：对应图表

## 参考结果（单机 CPU，8 客户端，CIFAR-10，seed=0）

| 方案 | 轮次 | 最终准确率 | ε | 单轮上行通信量 |
|---|---|---|---|---|
| FedAvg 基线 | 20 | 77.70% | — | 19.88 MB |
| 分层 Top-k（r=0.5） | 20 | 77.23% | — | 9.94 MB |
| DP σ=1.0 | 12 | 9.95% | 22.80 | 19.88 MB |
| 本方案 σ=1.0 | 12 | 9.95% | 22.80 | 9.94 MB |
| 本方案 σ=0.2 | 12 | 12.38% | 259.19 | 9.94 MB |
| 本方案 σ=0.05 | 12 | 39.96% | 2755.13 | 9.94 MB |

结论有两条：压缩在保留率 0.5 时把单轮上行通信量精确减半，而 20 轮准确率只损失 0.47 个百分点；客户端级 DP 在 8 客户端规模下不存在同时满足隐私与效用的参数组合——σ 越小效用越好但 ε 越大，σ=1.0 时噪声达信号幅度的约 125 倍，模型直接退化为随机水平。该边界由参与方数量决定，而非调参可解。

以上数值为特定环境下的单次运行结果（单一种子，未做重复实验），换机器或改轮次后会有差异，请以本地实际输出为准。

## 方法学边界（引用本仓库时请注意）

1. 本地训练使用普通 SGD，**没有**逐样本梯度裁剪与样本级加噪，因此本实现是**客户端级** DP，不是样本级 DP-SGD。
2. 聚合按本地样本量加权，噪声尺度为 `σ · C · max_weight`；若改为等权聚合，敏感度退化为 `C / n_clients`。
3. 通信量为**理论估算**：稀疏上传按“非零元素 × 4 字节”（fp16 数值 2 B + int16 索引 2 B）计，基线按“参数量 × 4 字节”计，不含模型下发、协议头、重传与网络时延，不是实测网络流量。
4. RDP 隐私会计为代码中的近似实现，给出的是上界估计，不等同于攻击实验下的实测隐私强度。
5. 模型为小型 CNN（约 62 万参数），绝对精度不宜与使用 ResNet 等大模型的工作直接比较。

## License

MIT