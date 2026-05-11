
1. 当前最好的 baseline 是哪个；
2. 4 个通道到底怎么算，防止队员搞错；
3. 当前结果是多少；
4. 数据目录怎么放；
5. 环境怎么装；
6. 怎么复现评估；
7. 怎么继续训练；
8. 大家改进时哪些东西不能改。

你不用理解太复杂。你现在就把下面这一整段复制到 `README.md` 最顶部即可。旧 README 内容保留在后面。

````markdown
# TE SI Baseline v1: Normalized Huber GraphSAGE

本项目当前统一 baseline 为：

`normalized_huber_beta05_graphsage_seed42_ep005`

该版本是目前整体 test 指标最好的版本。后续队员做模型改进时，默认都应该和这个版本比较。

---

## 1. 当前最佳 baseline 配置

| Item | Value |
|---|---|
| Model | MinimalGraphRegressor / GraphSAGE |
| Loss | Huber loss on normalized labels |
| Huber beta | 0.5 |
| Epochs | 5 |
| Batch size | 1 |
| Hidden dim | 64 |
| Num layers | 3 |
| Dropout | 0.1 |
| Learning rate | 1e-3 |
| Weight decay | 1e-4 |
| Node feature dim | 47 |
| Split file | `outputs/splits/random_seed42.json` |
| Normalization stats | `outputs/y_stats/y_stats_train.npz` |
| Best checkpoint | `outputs/experiments/normalized_huber_beta05_graphsage_seed42_ep005/train/best_model.pt` |

---

## 2. 4-channel label contract

当前 baseline 只预测 4 条 S 参数 loss dB 曲线。

通道顺序固定为：

```python
CHANNEL_NAMES = [
    "S11_loss_db",
    "S21_loss_db",
    "S12_loss_db",
    "S22_loss_db",
]
````

对应 `.s4p` 中的 S 参数矩阵索引为：

```python
S11_loss_db = -20 * log10(abs(s[:, 0, 0]) + eps)
S21_loss_db = -20 * log10(abs(s[:, 1, 0]) + eps)
S12_loss_db = -20 * log10(abs(s[:, 0, 1]) + eps)
S22_loss_db = -20 * log10(abs(s[:, 1, 1]) + eps)
```

也就是说：

| 通道          | 含义                             | `.s4p` 矩阵索引  |
| ----------- | ------------------------------ | ------------ |
| S11_loss_db | Port 1 return loss             | `s[:, 0, 0]` |
| S21_loss_db | Port 1 → Port 2 insertion loss | `s[:, 1, 0]` |
| S12_loss_db | Port 2 → Port 1 insertion loss | `s[:, 0, 1]` |
| S22_loss_db | Port 2 return loss             | `s[:, 1, 1]` |

标签形状固定为：

```text
y_curve: [300, 4]
y:       [1200]
```

flatten 顺序固定为 row-major：

```text
freq0_S11, freq0_S21, freq0_S12, freq0_S22,
freq1_S11, freq1_S21, freq1_S12, freq1_S22,
...
```

后续任何改进都不能改变通道顺序，也不能改变 flatten / unflatten 逻辑。

---

## 3. 当前最佳 test 结果

实验名：

```text
normalized_huber_beta05_graphsage_seed42_ep005
```

Fixed test split 上的结果：

| Metric                        |            Value |
| ----------------------------- | ---------------: |
| Test MAE                      |         2.122253 |
| Test RMSE                     |         3.814639 |
| Mean Relative Error           |          13.419% |
| Relative Error Q1 / Q3        | 2.167% / 17.760% |
| 36–48 GHz Mean Relative Error |          17.186% |
| Resonance MAE                 |         5.103 dB |
| Resonance Relative Error      |          22.369% |
| Smooth Loss                   |            3.346 |
| Oscillation Loss              |            1.111 |

结果文件：

```text
outputs/experiments/normalized_huber_beta05_graphsage_seed42_ep005/eval_test/metrics.json
outputs/experiments/normalized_huber_beta05_graphsage_seed42_ep005/eval_test/company_style_metrics.json
outputs/experiment_summary/summary_company_style_metrics.csv
```

---

## 4. 数据目录要求

代码目录和数据目录应并列放置：

```text
TE_CUP/
├── TE_SI_Minimal_Baseline_v0/
└── product_family_data/
```

默认数据路径：

```bash
--data-root ../product_family_data
```

不要把 `product_family_data` 放进代码目录内部。

---

## 5. 环境安装

推荐使用 conda：

```bash
conda create -n te_si python=3.12 -y
conda activate te_si

pip install -r requirements.txt
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install torch_geometric
```

如果服务器不是 CUDA 12.8，请根据服务器 CUDA 版本安装对应 PyTorch。

检查环境：

```bash
python scripts/00_check_environment.py
```

检查数据：

```bash
python scripts/01_check_dataset.py --data-root ../product_family_data
```

---

## 6. 复现当前最佳 baseline 评估

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/13_evaluate_normalized_baseline.py \
  --data-root ../product_family_data \
  --checkpoint outputs/experiments/normalized_huber_beta05_graphsage_seed42_ep005/train/best_model.pt \
  --split-file outputs/splits/random_seed42.json \
  --split test \
  --batch-size 1 \
  --node-feature-dim 47 \
  --experiment-name normalized_huber_beta05_graphsage_seed42_ep005
```

计算 company-style metrics：

```bash
python scripts/09_company_style_metrics.py \
  --predictions outputs/experiments/normalized_huber_beta05_graphsage_seed42_ep005/eval_test/predictions.npz
```

---

## 7. 重新训练当前最佳设置

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/14_train_normalized_huber_baseline.py \
  --data-root ../product_family_data \
  --split-file outputs/splits/random_seed42.json \
  --y-stats outputs/y_stats/y_stats_train.npz \
  --epochs 5 \
  --batch-size 1 \
  --node-feature-dim 47 \
  --hidden-dim 64 \
  --num-layers 3 \
  --dropout 0.1 \
  --lr 1e-3 \
  --weight-decay 1e-4 \
  --huber-beta 0.5 \
  --experiment-name your_experiment_name
```

注意：大家必须使用自己的 `--experiment-name`，避免覆盖已有结果。

---

## 8. 大家改进规则

为了保证实验可比较，以下内容不要改：

1. 不要改 `outputs/splits/random_seed42.json`
2. 不要改 4 个通道定义和顺序
3. 不要改 flatten / unflatten 逻辑
4. 不要改 `node_feature_dim=47`
5. 不要用 test split 调参
6. 每个实验必须使用新的 `--experiment-name`

推荐改进方向：

1. `global_mean_pool` 改成 `mean + max pooling`
2. 尝试使用 `edge_attr`，例如 GINEConv
3. 尝试 attention pooling
4. 设计 36–48 GHz 频段加权 loss
5. 设计 resonance-aware loss
6. 对 S11/S22 增加通道权重

---

## 9. 当前结论

当前最佳整体模型是：

```text
normalized_huber_beta05_graphsage_seed42_ep005
```

相较原始 GraphSAGE baseline：

| Experiment                                     | Mean Relative Error | 36–48 GHz Mean Relative Error |
| ---------------------------------------------- | ------------------: | ----------------------------: |
| baseline_graphsage_seed42_ep100                |             21.508% |                       27.441% |
| normalized_huber_beta05_graphsage_seed42_ep005 |             13.419% |                       17.186% |

说明：

* y normalization 有明显帮助；
* Huber loss 有明显帮助；
* 当前主要剩余问题集中在 S11/S22 和 resonance 区域；
* 后续改进应优先针对局部几何信息、edge_attr、frequency weighting 和 resonance-aware loss。

````

最简单操作就是：

```bash
cd ~/TE_CUP/TE_SI_Minimal_Baseline_v0
cp README.md README_backup_before_baseline_v1.md
nano README.md
````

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
