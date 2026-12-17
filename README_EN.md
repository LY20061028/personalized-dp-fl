# Personalized Privacy-Preserving Secure Federated Learning

A single-file PyTorch simulation of federated learning that combines **client-level differential privacy**, **layer-wise Top-k gradient compression**, and **local personalized fine-tuning**. It runs on CPU (Windows/Linux) with no dependency on FedML or other FL frameworks.

## Methods

- **FedAvg baseline** — clients train locally for a few epochs, upload model-state updates, and the server aggregates them weighted by local sample size.
- **Layer-wise Top-k compression** — a hard budget of `ratio × total parameters` is allocated across layers in proportion to their L2 norms; within each layer the largest-magnitude entries are kept and the residual is fed back to the next round.
- **Client-level DP** — each client's update is clipped to a global L2 norm `C`, aggregation is sample-weighted, and Gaussian noise with scale `σ · C · max_weight` is added to the aggregate. Privacy is accounted with an RDP composition bound and reported as (ε, δ)-DP with δ = 1e-5.
- **Personalized fine-tuning** — after federated training, each client continues training from the shared global model on its own data, without further aggregation, and per-client accuracy is reported.

Training order per round: local training → clipping → layer-wise Top-k → sample-weighted aggregation → noise addition.

## Repository layout

```
.
├── federated_experiment.py   # all four configurations
├── requirements.txt
├── README.md                 # Chinese
├── README_EN.md              # English
└── LICENSE                   # MIT
```

## Requirements

Python 3.10+ (developed on 3.15), PyTorch (CPU is enough), torchvision, NumPy, Matplotlib, PyArrow, Pillow.

```bash
python -m venv .venv
# Windows: .\.venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Data

CIFAR-10 is downloaded on first run from a Hugging Face mirror and cached to `data/cifar10.npz`. Alternatively, place your own `cifar10.npz` containing `x_train`, `y_train`, `x_test`, `y_test` and the download step is skipped.

## Usage

```bash
# smoke test: 5 rounds on a small subset
python federated_experiment.py --mode quick

# all four configurations
python federated_experiment.py --mode full --configs fedavg,tp,dp,ours --out results/all

# the combined method only, sigma = 0.05, 12 rounds
python federated_experiment.py --mode full --rounds 12 --configs ours --dp-sigma 0.05 --out results/ours_s005
```

Key options: `--clients` (default 8), `--alpha` (Dirichlet, 0.5), `--rounds`, `--local-epochs` (2), `--personal-epochs` (2), `--lr` (0.01), `--batch-size` (64), `--clip-norm` (1.0), `--dp-sigma` (1.0), `--seed` (0), `--configs`, `--out`, `--log-file`.

## Outputs

Each result directory contains `summary.csv` (final/best accuracy, ε, compression ratio, estimated traffic, mean/variance/range of per-client accuracy), `raw_results.json` (per-round curves and per-client accuracy), and the corresponding PNG figures.

## Reference results (single CPU machine, 8 clients, CIFAR-10, seed = 0)

| Configuration | Rounds | Final accuracy | ε | Uplink per round |
|---|---|---|---|---|
| FedAvg baseline | 20 | 77.70% | — | 19.88 MB |
| Layer-wise Top-k (r = 0.5) | 20 | 77.23% | — | 9.94 MB |
| DP σ = 1.0 | 12 | 9.95% | 22.80 | 19.88 MB |
| Ours σ = 1.0 | 12 | 9.95% | 22.80 | 9.94 MB |
| Ours σ = 0.2 | 12 | 12.38% | 259.19 | 9.94 MB |
| Ours σ = 0.05 | 12 | 39.96% | 2755.13 | 9.94 MB |

Two takeaways: with a keep-ratio of 0.5, compression halves the per-round uplink while losing only 0.47 percentage points after 20 rounds; and at 8 clients, client-level DP admits no parameter setting that satisfies both privacy and utility — smaller σ improves accuracy but inflates ε, while σ = 1.0 already makes the noise about 125× the per-coordinate signal and collapses training to chance level. That boundary is set by the number of participants, not by hyperparameter tuning.

These numbers are single-seed runs in one environment; expect variation on other hardware or round counts. Treat your own output as authoritative.

## Methodological scope

1. Local training uses plain SGD — there is **no** per-example clipping or per-example noising, so this is **client-level** DP, not record-level DP-SGD.
2. Aggregation is sample-size weighted, and the noise scale is `σ · C · max_weight`. With equal-weight aggregation the sensitivity degrades to `C / n_clients`.
3. Communication is **estimated**, not measured: sparse uploads are charged 4 bytes per non-zero (fp16 value + int16 index), dense uploads 4 bytes per parameter; downstream broadcast, protocol overhead, retransmission, and latency are excluded.
4. The RDP accountant is an approximation providing an upper bound; it is not an empirical privacy guarantee under attack.
5. The model is a small CNN (~621k parameters); absolute accuracy is not directly comparable with work using ResNet-scale models.

## License

MIT