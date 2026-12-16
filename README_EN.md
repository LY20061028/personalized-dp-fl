# Secure Federated Learning with Personalized Privacy Protection

[中文说明](README.md)

This repository provides a single-file PyTorch simulation of federated learning on CIFAR-10. It combines client-level differential privacy, layer-wise Top-k update compression, and personalized local fine-tuning. Four reproducible configurations are included: FedAvg, compression only, DP only, and the combined method. FedML is not required, and the experiment can run on a Windows CPU-only machine.

## Methods

- **FedAvg baseline**: Every client receives the same global model, trains on its local dataset, and uploads a model-state update. The server averages updates with equal client weights.
- **Layer-wise Top-k**: The retention budget is allocated across layers in proportion to their update L2 norms. The largest-magnitude entries are retained layer by layer, while discarded values are kept in an error-feedback residual.
- **Client-level DP**: Each client update is clipped by its global L2 norm. Gaussian noise is added after equal-weight aggregation, and the privacy budget is estimated with the approximate RDP accounting formula implemented in the script.
- **Personalized fine-tuning**: After all federated rounds, each client starts from the same final global model, continues training on local data without further aggregation, and is evaluated on its own test subset.

The implemented pipeline is local training, update clipping, layer-wise Top-k, equal-weight aggregation, and noise addition to the aggregated update. The privacy granularity is the client rather than an individual sample. Communication cost is calculated analytically rather than measured over a network.

## Repository layout

```text
personalized-dp-fl/
├── federated_experiment.py
├── requirements.txt
├── README.md
├── README_EN.md
└── LICENSE
```

## Requirements

- Windows 10/11, or another platform supported by PyTorch
- Python 3.15
- PyTorch 2.15.0+cpu
- torchvision 0.29.2
- NumPy, Matplotlib, PyArrow, and Pillow

Run the following commands in the repository directory:

```powershell
py -3.15 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell execution policy prevents environment activation, use `.\.venv\Scripts\python.exe` in place of `python` in the commands below. No system policy change is required.

## Data preparation

The experiment uses CIFAR-10. On the first run, the script downloads train and test Parquet files from a Hugging Face mirror, decodes them, and creates `data/cifar10.npz`. Later runs load this cache directly. The default data directory is `data`, which can be changed with `--data-root`.

You may also provide `cifar10.npz` in advance. It must contain four arrays: `x_train`, `y_train`, `x_test`, and `y_test`. A valid cache skips the download step.

## Reproduction

Run a quick end-to-end check:

```powershell
python federated_experiment.py --mode quick
```

Run the four full configurations separately:

```powershell
python federated_experiment.py --mode full --configs fedavg --out results/fedavg
python federated_experiment.py --mode full --configs tp --out results/topk
python federated_experiment.py --mode full --configs dp --out results/dp
python federated_experiment.py --mode full --configs ours --out results/ours
```

Run all configurations in one process:

```powershell
python federated_experiment.py --mode full --configs fedavg,tp,dp,ours --out results/all
```

Quick mode defaults to five rounds and 2,000 globally retained test samples. Per-client training subsampling is capped at `2000 // clients`. Full mode defaults to 30 rounds without automatic subsampling. Settings can be adjusted with `--rounds`, `--clients`, `--alpha`, `--batch-size`, `--lr`, `--clip-norm`, and `--seed`. The main workflow fixes the compression ratio at 0.5 and the noise multiplier at 1.0.

## Outputs and result examples

Each configuration writes `summary.csv`, `raw_results.json`, and `accuracy_curve.png`. A configuration with personalization also writes `per_client_acc.png`. The summary contains final and best accuracy, `epsilon`, communication ratio, estimated total communication, and the mean, variance, and range of personalized client accuracies.

Existing records in the project task card provide examples of these fields: FedAvg recorded 77.70% accuracy with 20 rounds, eight clients, and a single CPU machine; client-level DP recorded `ε=13.232`; and a compression ratio of 0.5 reduced estimated upload communication by 50%. These are existing project records, not results automatically reproduced in a new environment, and they do not constitute a completed four-way comparison. Use generated output files for actual reproduction results.

## Methodological limitations

1. Local training uses ordinary SGD without per-sample gradient clipping or record-level noise. It must not be described as record-level DP-SGD.
2. Aggregation uses equal client weights rather than local-sample-count weighting.
3. Compression is applied to model-state updates. Communication accounting assumes two bytes for each retained value and two bytes for its index. It excludes model download, protocol overhead, retransmission, and network latency.
4. RDP accounting is an approximation implemented in the script, with `δ=1e-5` by default.

## License

This project is released under the [MIT License](LICENSE).
