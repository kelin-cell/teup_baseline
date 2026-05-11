# TE SI Minimal Baseline

This is a minimal GNN/SI prediction project skeleton for TE AI Cup work.

Current scope:

- Check the local Python environment.
- Check the dataset structure.
- Read a few `graph_data.pt` files on CPU.
- Read a few `.s4p` files with scikit-rf.

This project does not include training code yet.

## Project Structure

```text
TE_SI_Minimal_Baseline/
├── README.md
├── requirements.txt
├── requirements-torch-cpu.txt
├── .gitignore
├── configs/
│   └── default.yaml
├── scripts/
│   ├── 00_check_environment.py
│   └── 01_check_dataset.py
├── src/
│   └── te_si_baseline/
│       ├── __init__.py
│       ├── paths.py
│       └── utils.py
└── outputs/
    └── .gitkeep
```

## Create Virtual Environment on Windows PowerShell

```powershell
cd TE_SI_Minimal_Baseline
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
```

If PowerShell blocks virtual environment activation, run this command once in the current PowerShell session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate again:

```powershell
.\.venv\Scripts\activate
```

## Install Dependencies

Install basic dependencies:

```powershell
pip install -r requirements.txt
```

Install CPU PyTorch:

```powershell
pip install -r requirements-torch-cpu.txt
```

Install PyTorch Geometric:

```powershell
pip install torch_geometric
```

Local CPU installation is enough for reading `graph_data.pt`, checking data, and running small tests. Later, for large-scale training on a GPU server, install the PyTorch GPU build that matches the server CUDA version. Do not hard-code a CUDA version in this local project.

## Check Environment

```powershell
python scripts/00_check_environment.py
```

The script prints Python version, package import status, PyTorch version, CUDA availability, and PyTorch Geometric version if available.

## Check Dataset

From inside `TE_SI_Minimal_Baseline`:

```powershell
python scripts/01_check_dataset.py --data-root ../product_family_data
```

The script checks `index.csv`, counts key dataset files, reads up to three `graph_data.pt` files, and reads up to three `.s4p` files.

## Step 2: Inspect graph_data.pt Structure

```powershell
python scripts/02_inspect_graph_pt.py --data-root ../product_family_data --max-files 3
```

This script confirms the real internal structure of `graph_data.pt`. The current
`graph_data.pt` files load as dictionaries, not direct PyG `Data` objects, so we
must inspect keys and tensor shapes before writing `dataset.py` or any training
code.

## Step 3: Check .s4p Label Extraction

```powershell
python scripts/03_check_labels.py --data-root ../product_family_data --max-files 5
```

To save label check plots:

```powershell
python scripts/03_check_labels.py --data-root ../product_family_data --max-files 5 --save-plots
```

The first minimal baseline will predict four basic curves:

- `S11_loss_db`
- `S21_loss_db`
- `S12_loss_db`
- `S22_loss_db`

Each sample label has shape `[300, 4]`. Later training code can either flatten it
to 1200 values or keep it as `[300, 4]`.

## Step 4: Check Dataset Loader

```powershell
python scripts/04_check_dataset_loader.py --data-root ../product_family_data --max-samples 5 --batch-size 2
```

This script combines the graph structure from `graph_data.pt` with labels
extracted from `.s4p`, then checks whether PyG `DataLoader` can batch samples
correctly.

## Step 5: Check Model Forward Pass

```powershell
python scripts/05_check_model_forward.py --data-root ../product_family_data --max-samples 4 --batch-size 2
```

This script only checks whether the model can accept a PyG batch and output
`[batch_size, 1200]`. It does not train the model and does not save weights.

## Step 6: Train Minimal Baseline

Local small-scale test:

```powershell
python scripts/06_train_minimal_baseline.py --data-root ../product_family_data --max-samples 20 --epochs 5 --batch-size 1
```

Faster smoke test:

```powershell
python scripts/06_train_minimal_baseline.py --data-root ../product_family_data --max-samples 4 --epochs 2 --batch-size 1
```

This script trains `MinimalGraphRegressor` and saves `best_model.pt`,
`last_model.pt`, and `train_log.csv` to `outputs/minimal_baseline/`.
Local CPU training is only for verifying the pipeline. Formal training should be
moved to a GPU server.

## 4-Channel Label Contract

The current baseline always predicts these four channels in this exact order:

- `S11_loss_db`
- `S21_loss_db`
- `S12_loss_db`
- `S22_loss_db`

The label shape is fixed as `[300, 4]`. Flattening uses row-major order:

```text
freq0_S11, freq0_S21, freq0_S12, freq0_S22,
freq1_S11, freq1_S21, freq1_S12, freq1_S22,
...
```

It must not be changed to all S11 first, then all S21.

Check the label contract:

```powershell
python scripts/03b_check_label_contract.py --data-root ../product_family_data --max-files 3
```

## Node Feature Dimension Contract

Some samples may have 45 node features while others have 46. Training uses
`node_feature_dim=max_dim` and pads smaller feature matrices on the right with
zeros. It does not truncate larger feature matrices.

Scan graph feature dimensions:

```powershell
python scripts/04b_scan_graph_feature_dims.py --data-root ../product_family_data --max-samples 9999
```

The fixed training command can auto-detect the maximum feature dimension:

```powershell
python scripts/06_train_minimal_baseline.py --data-root ../product_family_data --max-samples 20 --epochs 5 --batch-size 1
```

## Step 7: Evaluate Minimal Baseline

```powershell
python scripts/07_evaluate_minimal_baseline.py --data-root ../product_family_data --checkpoint outputs/minimal_baseline/best_model.pt --max-samples 20 --batch-size 1 --node-feature-dim 46
```

If evaluating a model trained on all samples, use the full-data feature contract:

```powershell
python scripts/07_evaluate_minimal_baseline.py --data-root ../product_family_data --checkpoint outputs/minimal_baseline/best_model.pt --batch-size 1 --node-feature-dim 47
```

Evaluation saves `metrics.json`, `predictions.npz`, and sample plots to
`outputs/minimal_baseline_eval/`.

## Step 8: Create And Use Fixed Splits

Create a fixed split:

```powershell
python scripts/08_create_splits.py --data-root ../product_family_data --output outputs/splits/random_seed42.json --seed 42
```

Train with the fixed split:

```powershell
python scripts/06_train_minimal_baseline.py --data-root ../product_family_data --split-file outputs/splits/random_seed42.json --epochs 20 --batch-size 1 --node-feature-dim 47
```

Evaluate the test split:

```powershell
python scripts/07_evaluate_minimal_baseline.py --data-root ../product_family_data --checkpoint outputs/minimal_baseline/best_model.pt --split-file outputs/splits/random_seed42.json --split test --batch-size 1 --node-feature-dim 47
```

Formal baseline comparisons must use a fixed split. Future model changes should
be compared using the same split JSON file.

## Experiment Management

Use a different `--experiment-name` for every formal run to avoid overwriting
previous checkpoints, logs, metrics, and plots.

Recommended baseline v0 training command:

```powershell
python scripts/06_train_minimal_baseline.py ^
  --data-root ../product_family_data ^
  --split-file outputs/splits/random_seed42.json ^
  --epochs 5 ^
  --batch-size 1 ^
  --node-feature-dim 47 ^
  --experiment-name baseline_graphsage_seed42_ep005
```

Recommended baseline v0 test evaluation command:

```powershell
python scripts/07_evaluate_minimal_baseline.py ^
  --data-root ../product_family_data ^
  --checkpoint outputs/experiments/baseline_graphsage_seed42_ep005/train/best_model.pt ^
  --split-file outputs/splits/random_seed42.json ^
  --split test ^
  --batch-size 1 ^
  --node-feature-dim 47 ^
  --experiment-name baseline_graphsage_seed42_ep005
```

Training outputs are saved to:

```text
outputs/experiments/baseline_graphsage_seed42_ep005/train/
```

Evaluation outputs are saved to:

```text
outputs/experiments/baseline_graphsage_seed42_ep005/eval_test/
```
