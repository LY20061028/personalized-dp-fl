# -*- coding: utf-8 -*-
"""
基于个性化隐私保护的安全联邦学习 —— 实验主脚本（自建 PyTorch 仿真，不依赖 FedML）

包含四部分：
  1) FedAvg 基线（Dirichlet Non-IID 划分，8 客户端）
  2) 客户端级 DP-SGD（更新裁剪 + 高斯噪声 + RDP 隐私会计）
  3) 分层 Top-k 梯度压缩（按层梯度范数分配压缩率 + 误差反馈）
  4) 个性化本地微调（全局模型 -> 各客户端本地微调，测性能分布）

用法：
  python federated_experiment.py --mode quick    # 冒烟测试，2-5 分钟
  python federated_experiment.py --mode full     # 完整实验（建议在 GPU 机器上跑）

说明：
  - 隐私会计为 RDP 组合的近似上界，假设为「客户端级 DP」（对客户端上传的模型更新做裁剪与加噪），
    不是样本级（record-level）DP，论文/报告里必须如实这样写。
"""

import argparse
import csv
import json
import math
import os
import sys
import time
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as T

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
except Exception:
    pass

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2023, 0.1994, 0.2010)


# ---------------------------------------------------------------- 基础工具
def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ArrayDataset(torch.utils.data.Dataset):
    """内存版 CIFAR-10 数据集（uint8 NHWC），避免依赖 torchvision 的慢速下载源"""

    def __init__(self, x, y):
        self.x = x
        self.targets = np.asarray(y)
        self.tf = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        from PIL import Image
        img = Image.fromarray(self.x[i])
        return self.tf(img), int(self.targets[i])


def _download(url, dst):
    import urllib.request
    if os.path.exists(dst) and os.path.getsize(dst) > 1e7:
        return
    print("下载 %s -> %s" % (url, dst))
    urllib.request.urlretrieve(url, dst)


def _parquet_to_npz(parquet_path):
    import io
    import pyarrow.parquet as pq
    from PIL import Image
    t = pq.read_table(parquet_path, columns=["img", "label"])
    raw = t.column("img").to_pylist()
    y = t.column("label").to_numpy().astype(np.int64)
    x = np.stack([np.asarray(Image.open(io.BytesIO(e["bytes"])).convert("RGB")) for e in raw])
    return x, y


def load_cifar(root):
    """优先读本地 cifar10.npz 缓存；没有则从 parquet 构建（一次性缓存）"""
    os.makedirs(root, exist_ok=True)
    npz = os.path.join(root, "cifar10.npz")
    if os.path.exists(npz):
        arr = np.load(npz)
        return ArrayDataset(arr["x_train"], arr["y_train"]), ArrayDataset(arr["x_test"], arr["y_test"])

    base = "https://hf-mirror.com/datasets/uoft-cs/cifar10/resolve/main/plain_text/"
    tr_pq = os.path.join(root, "train.parquet")
    te_pq = os.path.join(root, "test.parquet")
    _download(base + "train-00000-of-00001.parquet", tr_pq)
    _download(base + "test-00000-of-00001.parquet", te_pq)

    print("解析 parquet 并缓存为 npz（首次约 1-2 分钟）...")
    x_train, y_train = _parquet_to_npz(tr_pq)
    x_test, y_test = _parquet_to_npz(te_pq)
    np.savez_compressed(npz, x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test)
    print("已缓存:", npz)
    return ArrayDataset(x_train, y_train), ArrayDataset(x_test, y_test)


def dirichlet_split(targets, n_clients, alpha, seed):
    """按 Dirichlet(alpha) 把样本分给各客户端（类别维度上划分）"""
    rng = np.random.default_rng(seed)
    targets = np.asarray(targets)
    n_classes = int(targets.max()) + 1
    client_idx = [[] for _ in range(n_clients)]
    for c in range(n_classes):
        idx_c = np.where(targets == c)[0]
        rng.shuffle(idx_c)
        props = rng.dirichlet(np.repeat(alpha, n_clients))
        counts = np.floor(props * len(idx_c)).astype(int)
        # 剩余样本补给比例最大的客户端，避免丢样本
        rest = len(idx_c) - counts.sum()
        if rest > 0:
            counts[int(np.argmax(props))] += rest
        start = 0
        for cid in range(n_clients):
            client_idx[cid].extend(idx_c[start:start + counts[cid]].tolist())
            start += counts[cid]
    return client_idx


# ---------------------------------------------------------------- 模型
class SmallCNN(nn.Module):
    """CIFAR-10 小卷积网络，约 0.3M 参数，CPU 也能跑"""

    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 4 * 4, 256), nn.ReLU(inplace=True), nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ---------------------------------------------------------------- 参数/状态工具
def get_state(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def set_state(model, state):
    model.load_state_dict(state)


def sub_state(a, b):
    out = {}
    for k in a:
        if a[k].is_floating_point():
            out[k] = a[k] - b[k]
        else:  # num_batches_tracked 之类的整型缓冲，不参与差分更新
            out[k] = torch.zeros_like(b[k])
    return out


def state_l2(s):
    total = 0.0
    for k, v in s.items():
        if v.is_floating_point():
            total += float(v.pow(2).sum())
    return math.sqrt(total)


def clip_state(delta, C):
    """按全局 L2 范数裁剪客户端更新"""
    n = state_l2(delta)
    if n <= C or n == 0.0:
        return delta, 1.0
    f = C / n
    return {k: (v * f if v.is_floating_point() else v) for k, v in delta.items()}, f


def add_noise(delta, sigma, C, n_clients, max_weight=None):
    """对聚合后的更新加高斯噪声。
    等权平均时敏感度为 C / n_clients；按样本量加权时敏感度为 C * max_weight。"""
    if max_weight is None:
        std = sigma * C / n_clients
    else:
        std = sigma * C * max_weight
    out = {}
    for k, v in delta.items():
        if v.is_floating_point() and v.numel() > 0:
            out[k] = v + torch.randn_like(v) * std
        else:
            out[k] = v
    return out


def merge_state(state, delta):
    out = {}
    for k, v in state.items():
        if v.is_floating_point():
            out[k] = v + delta[k]
        else:
            out[k] = v
    return out


# ---------------------------------------------------------------- 分层 Top-k 压缩
def allocate_budget(delta, base_ratio):
    """按层梯度 L2 范数把「保留总数」分配到各层：重要层多保留，冗余层少保留。
    总保留量严格等于 base_ratio * 全部参数量，保证压缩率指标真实可比。"""
    keys = [k for k, v in delta.items() if v.is_floating_point() and v.numel() > 1]
    if not keys:
        return {}
    total = sum(int(delta[k].numel()) for k in keys)
    budget = max(len(keys), int(round(base_ratio * total)))
    norms = np.array([float(delta[k].norm()) for k in keys])
    weights = norms / norms.sum() if norms.sum() > 0 else np.ones(len(keys)) / len(keys)

    raw = weights * budget
    base_counts = np.floor(raw).astype(int)
    counts = {k: int(min(max(1, base_counts[i]), delta[k].numel())) for i, k in enumerate(keys)}
    left = budget - sum(counts.values())
    for i in np.argsort(-(raw - base_counts)):
        if left <= 0:
            break
        k = keys[i]
        add = min(left, int(delta[k].numel()) - counts[k])
        counts[k] += add
        left -= add
    return counts


def topk_compress(delta, counts, residual):
    """逐层 top-k 稀疏化 + 误差反馈（residual 保存被丢弃部分，下一轮补上）"""
    out, nnz, numel = {}, 0, 0
    for k, v in delta.items():
        if not v.is_floating_point():
            out[k] = v
            continue
        numel += v.numel()
        kk = counts.get(k)
        if kk is None or v.numel() <= 1:
            out[k] = v
            if v.numel() > 1:
                nnz += v.numel()
            continue
        buf = residual.get(k)
        work = v if buf is None else v + buf
        thr = torch.topk(work.abs().flatten(), kk).values.min()
        mask = work.abs() >= thr
        comp = torch.where(mask, work, torch.zeros_like(work))
        residual[k] = work - comp
        out[k] = comp
        nnz += int(mask.sum())
    return out, nnz, numel


def zero_residual(model):
    return {k: torch.zeros_like(v) for k, v in model.state_dict().items() if v.is_floating_point()}


# ---------------------------------------------------------------- 隐私会计（RDP 近似）
def rdp_eps(sigma, rounds, delta=1e-5):
    """T 轮高斯机制组成的 (eps, delta)-DP 近似上界"""
    if sigma <= 0:
        return float("inf")
    best = float("inf")
    for alpha in np.arange(1.1, 128.0, 0.5):
        eps_rdp = rounds * alpha / (2.0 * sigma ** 2)
        eps = eps_rdp + math.log(1.0 / delta) / (alpha - 1)
        best = min(best, eps)
    return max(best, 0.0)


def sigma_for_eps(target_eps, rounds, delta=1e-5):
    """反解：给定目标 eps，求所需噪声乘子 sigma"""
    lo, hi = 0.05, 500.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if rdp_eps(mid, rounds, delta) > target_eps:
            lo = mid
        else:
            hi = mid
    return hi


# ---------------------------------------------------------------- 训练/评估
def local_train(model, loader, epochs, lr, device, momentum=0.9, wd=5e-4):
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=wd)
    crit = nn.CrossEntropyLoss()
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            crit(model(x), y).backward()
            opt.step()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x).argmax(1)
        correct += int((pred == y).sum())
        total += y.numel()
    return correct / max(total, 1)


# ---------------------------------------------------------------- 单组实验
def run_experiment(name, args, data, device,
                   dp_sigma=None, compress_ratio=None, personalize=False,
                   log=print):
    train_ds, test_ds, tr_idx, te_idx = data
    n_clients = args.clients

    loaders = []
    for cid in range(n_clients):
        sub = Subset(train_ds, tr_idx[cid])
        loaders.append(DataLoader(sub, batch_size=args.batch_size, shuffle=True, num_workers=0))

    eval_idx = sorted({i for c in te_idx for i in c})
    if not eval_idx:
        eval_idx = list(range(len(test_ds)))
    test_loader = DataLoader(Subset(test_ds, eval_idx),
                             batch_size=256, shuffle=False, num_workers=0)

    model = SmallCNN().to(device)
    global_state = get_state(model)
    residuals = [zero_residual(model) for _ in range(n_clients)]

    full_bytes_per_round = sum(v.numel() * 4 for v in global_state.values() if v.is_floating_point()) * n_clients
    comp_bytes_total = 0.0
    curve, comm_ratio_rounds = [], []

    C = args.clip_norm
    # 各客户端本地样本数权重（FedAvg 标准做法：按样本量加权，而非等权）
    weights = np.array([len(tr_idx[cid]) for cid in range(n_clients)], dtype=np.float64)
    weights = weights / weights.sum()
    log("  [%s] 客户端样本权重: %s" % (name, ["%.3f" % w for w in weights]))

    for r in range(args.rounds):
        t0 = time.time()
        deltas, nnz_sum, numel_sum = [], 0, 0
        for cid in range(n_clients):
            local = SmallCNN().to(device)
            set_state(local, global_state)
            local_train(local, loaders[cid], args.local_epochs, args.lr, device)
            delta = sub_state(get_state(local), global_state)
            if dp_sigma is not None:
                delta, _ = clip_state(delta, C)
            if compress_ratio is not None:
                counts = allocate_budget(delta, compress_ratio)
                delta, nnz, numel = topk_compress(delta, counts, residuals[cid])
                nnz_sum += nnz
                numel_sum += numel
            else:
                send = sum(int(v.numel()) for v in delta.values() if v.is_floating_point())
                nnz_sum += send
                numel_sum += send
            deltas.append(delta)

        # 聚合：按各客户端本地样本数加权（FedAvg 标准做法，而非等权平均）
        agg = {}
        for k, v in global_state.items():
            if v.is_floating_point():
                agg[k] = sum(d[k] * float(w) for d, w in zip(deltas, weights))
            else:
                agg[k] = v
        if dp_sigma is not None:
            agg = add_noise(agg, dp_sigma, C, n_clients, float(weights.max()))
        global_state = merge_state(global_state, agg)

        acc = evaluate(model_with(model, global_state), test_loader, device)
        curve.append(acc)

        if compress_ratio is not None:
            comp_bytes = nnz_sum * 4  # 稀疏上传：fp16 数值(2B) + int16 索引(2B)
            comm_ratio_rounds.append(comp_bytes / full_bytes_per_round)
            comp_bytes_total += comp_bytes

        log("  [%s] round %d/%d  acc=%.4f  time=%.1fs"
            % (name, r + 1, args.rounds, acc, time.time() - t0))

    result = {
        "name": name,
        "acc_final": curve[-1],
        "acc_best": max(curve),
        "curve": curve,
        "rounds": args.rounds,
        "dp_sigma": dp_sigma,
        "eps": rdp_eps(dp_sigma, args.rounds) if dp_sigma is not None else None,
        "compress_ratio": compress_ratio,
        "comm_ratio": float(np.mean(comm_ratio_rounds)) if comm_ratio_rounds else 1.0,
        "comm_GB": comp_bytes_total / 1e9 if compress_ratio is not None else
                   full_bytes_per_round * args.rounds / 1e9,
    }

    # 个性化：各客户端在本地数据上微调，再看各自测试集的性能分布
    if personalize:
        per_client_acc = []
        for cid in range(n_clients):
            local = SmallCNN().to(device)
            set_state(local, global_state)
            local_train(local, loaders[cid], args.personal_epochs, args.lr * 0.5, device)
            sub_test = DataLoader(Subset(test_ds, te_idx[cid]), batch_size=256, shuffle=False, num_workers=0)
            per_client_acc.append(evaluate(local, sub_test, device))
        result["per_client_acc"] = per_client_acc
        result["per_client_mean"] = float(np.mean(per_client_acc))
        result["per_client_var"] = float(np.var(per_client_acc))
        result["per_client_gap"] = float(max(per_client_acc) - min(per_client_acc))
        log("  [%s] 个性化后 各客户端 acc: %s" % (name, ["%.3f" % a for a in per_client_acc]))

    return result


def model_with(model, state):
    set_state(model, state)
    return model


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["quick", "full"], default="quick")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--clients", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--local-epochs", type=int, default=2)
    ap.add_argument("--personal-epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--clip-norm", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=0)
    ap.add_argument("--configs", default="fedavg,tp,dp,ours",
                    help="要跑哪几组，逗号分隔：fedavg,tp,dp,ours")
    ap.add_argument("--log-file", default="",
                    help="同时把运行日志写入该文件（UTF-8），避免 shell 重定向造成乱码")
    ap.add_argument("--dp-sigma", type=float, default=1.0,
                    help="DP 噪声乘子 sigma，默认 1.0")
    ap.add_argument("--train-subset", type=int, default=0)
    ap.add_argument("--test-subset", type=int, default=0)
    args = ap.parse_args()

    if args.log_file:
        class _Tee:
            def __init__(self, path):
                self.f = open(path, "w", encoding="utf-8", buffering=1)

            def write(self, s):
                sys.__stdout__.write(s)
                self.f.write(s)

            def flush(self):
                sys.__stdout__.flush()
                self.f.flush()

        sys.stdout = _Tee(args.log_file)

    if args.mode == "quick":
        args.rounds = args.rounds or 5
        args.train_subset = args.train_subset or 2000
        args.test_subset = args.test_subset or 2000
        args.local_epochs = 1
        args.personal_epochs = 1
    else:
        args.rounds = args.rounds or 30
        args.train_subset = args.train_subset or 0
        args.test_subset = args.test_subset or 0

    os.makedirs(args.out, exist_ok=True)
    set_seed(args.seed)
    device = get_device()
    torch.set_num_threads(max(1, (os.cpu_count() or 4)))
    print("device=%s  python3=%s" % (device, torch.__version__))

    train_ds, test_ds = load_cifar(args.data_root)
    tr_targets = np.asarray(train_ds.targets)
    te_targets = np.asarray(test_ds.targets)

    # 子采样（quick 模式用于快速验证流程）
    tr_idx = dirichlet_split(tr_targets, args.clients, args.alpha, args.seed)
    if args.train_subset:
        rng = np.random.default_rng(args.seed + 1)
        tr_idx = [rng.choice(np.array(i), size=min(len(i), args.train_subset // args.clients),
                             replace=False).tolist() for i in tr_idx]
    te_idx = dirichlet_split(te_targets, args.clients, args.alpha, args.seed + 7)
    if args.test_subset:
        rng = np.random.default_rng(args.seed + 2)
        # 全局测试集也做子采样，保证 quick 模式够快
        keep = rng.choice(len(test_ds), size=min(len(test_ds), args.test_subset), replace=False)
        keep = set(keep.tolist())
        te_idx = [[i for i in c if i in keep] for c in te_idx]

    print("各客户端训练样本数:", [len(i) for i in tr_idx])
    data = (train_ds, test_ds, tr_idx, te_idx)

    results = []
    t_start = time.time()
    picked = [c.strip() for c in args.configs.split(",") if c.strip()]

    if "fedavg" in picked:
        print("\n== 实验 1: FedAvg 基线（无隐私、无压缩）==")
        results.append(run_experiment("FedAvg 基线", args, data, device))

    if "tp" in picked:
        print("\n== 实验 2: 分层 Top-k 压缩（压缩率 0.5）==")
        results.append(run_experiment("分层Top-k(0.5)", args, data, device, compress_ratio=0.5))

    if "dp" in picked:
        print("\n== 实验 3: 客户端级 DP-SGD（sigma=%.3g）==" % args.dp_sigma)
        results.append(run_experiment("DP-FedAvg(σ=%.3g)" % args.dp_sigma, args, data, device,
                                      dp_sigma=args.dp_sigma))

    if "ours" in picked:
        print("\n== 实验 4: 本方案 DP + 分层压缩 + 个性化微调 ==")
        results.append(run_experiment("本方案", args, data, device,
                                      dp_sigma=args.dp_sigma, compress_ratio=0.5, personalize=True))

    # ---------------- 结果落盘
    csv_path = os.path.join(args.out, "summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["方案", "最终准确率", "最优准确率", "epsilon", "通信压缩比", "总通信量(GB)",
                    "个性化均值", "个性化方差", "个性化极差"])
        for r in results:
            w.writerow([r["name"], "%.4f" % r["acc_final"], "%.4f" % r["acc_best"],
                        "-" if r["eps"] is None else "%.3f" % r["eps"],
                        "%.3f" % r["comm_ratio"], "%.4f" % r["comm_GB"],
                        "%.4f" % r["per_client_mean"] if "per_client_mean" in r else "-",
                        "%.5f" % r["per_client_var"] if "per_client_var" in r else "-",
                        "%.4f" % r["per_client_gap"] if "per_client_gap" in r else "-"])

    with open(os.path.join(args.out, "raw_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # 图 1：准确率曲线
    plt.figure(figsize=(7, 4.5))
    for r in results:
        plt.plot(range(1, len(r["curve"]) + 1), r["curve"], marker="o", ms=3, label=r["name"])
    plt.xlabel("通信轮次")
    plt.ylabel("CIFAR-10 测试准确率")
    plt.title("不同方案准确率收敛曲线（8客户端，Dirichlet α=%.1f）" % args.alpha)
    plt.grid(alpha=0.3)
    plt.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "accuracy_curve.png"), dpi=160)
    plt.close()

    # 图 2：个性化前后各客户端性能
    best = [r for r in results if "per_client_acc" in r]
    if best:
        r = best[0]
        x = np.arange(len(r["per_client_acc"]))
        plt.figure(figsize=(7, 4))
        plt.bar(x, r["per_client_acc"], color="#4C72B0")
        plt.axhline(r["per_client_mean"], color="r", ls="--", label="均值 %.3f" % r["per_client_mean"])
        plt.xticks(x, ["C%d" % (i + 1) for i in x])
        plt.ylabel("客户端本地测试准确率")
        plt.title("个性化后各客户端性能分布（极差 %.3f）" % r["per_client_gap"])
        plt.ylim(0, 1)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(args.out, "per_client_acc.png"), dpi=160)
        plt.close()

    print("\n总耗时 %.1f 分钟，结果已写入 %s" % ((time.time() - t_start) / 60, os.path.abspath(args.out)))
    print(open(csv_path, encoding="utf-8-sig").read())


if __name__ == "__main__":
    main()
