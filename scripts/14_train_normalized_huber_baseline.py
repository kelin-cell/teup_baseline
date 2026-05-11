from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.exceptions import InconsistentVersionWarning
from torch_geometric.loader import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from te_si_baseline.constants import CHANNEL_NAMES, OUTPUT_DIM  # noqa: E402
from te_si_baseline.dataset import TESIGraphDataset  # noqa: E402
from te_si_baseline.model import MinimalGraphRegressor, count_parameters  # noqa: E402
from te_si_baseline.normalization import ChannelYNormalizer  # noqa: E402
from te_si_baseline.splits import load_split  # noqa: E402


warnings.filterwarnings("ignore", category=InconsistentVersionWarning)


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(device_arg: str) -> torch.device:
    """Choose cpu/cuda device."""
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def resolve_output_dir(args) -> Path:
    """Resolve output directory."""
    if args.output_dir is not None:
        return Path(args.output_dir)

    if args.experiment_name is not None:
        return Path("outputs") / "experiments" / args.experiment_name / "train"

    return Path("outputs") / "normalized_baseline"


def save_json(obj: dict, path: Path) -> None:
    """Save dict as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def print_summary(title: str, summary: dict) -> None:
    """Pretty print dataset summary."""
    print(title)
    for k, v in summary.items():
        print(f"  {k}: {v}")


def train_one_epoch(model, loader, optimizer, normalizer, device, args):
    """Train for one epoch on normalized y."""
    model.train()

    total_norm_mse = 0.0
    total_db_mae = 0.0
    total_graphs = 0

    for batch in loader:
        batch = batch.to(device)

        if batch.y.shape[-1] != OUTPUT_DIM:
            raise ValueError(f"batch.y should have last dim {OUTPUT_DIM}, got {tuple(batch.y.shape)}")

        y_norm = normalizer.normalize_flat_torch(batch.y)

        pred_norm = model(batch)

        if pred_norm.shape != y_norm.shape:
            raise ValueError(f"pred_norm shape {tuple(pred_norm.shape)} != y_norm shape {tuple(y_norm.shape)}")

        loss = F.smooth_l1_loss(pred_norm, y_norm, beta=args.huber_beta)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            pred_db = normalizer.denormalize_flat_torch(pred_norm)
            db_mae = torch.mean(torch.abs(pred_db - batch.y))

        n = batch.num_graphs
        total_norm_mse += loss.item() * n
        total_db_mae += db_mae.item() * n
        total_graphs += n

    return total_norm_mse / total_graphs, total_db_mae / total_graphs


@torch.no_grad()
def evaluate_one_epoch(model, loader, normalizer, device):
    """Evaluate normalized loss and original dB MAE/RMSE."""
    model.eval()

    total_norm_mse = 0.0
    total_db_mae = 0.0
    total_db_mse = 0.0
    total_graphs = 0

    for batch in loader:
        batch = batch.to(device)

        y_norm = normalizer.normalize_flat_torch(batch.y)
        pred_norm = model(batch)

        norm_mse = F.mse_loss(pred_norm, y_norm)

        pred_db = normalizer.denormalize_flat_torch(pred_norm)
        db_abs_err = torch.abs(pred_db - batch.y)
        db_sq_err = (pred_db - batch.y) ** 2

        db_mae = torch.mean(db_abs_err)
        db_mse = torch.mean(db_sq_err)

        n = batch.num_graphs
        total_norm_mse += norm_mse.item() * n
        total_db_mae += db_mae.item() * n
        total_db_mse += db_mse.item() * n
        total_graphs += n

    avg_norm_mse = total_norm_mse / total_graphs
    avg_db_mae = total_db_mae / total_graphs
    avg_db_mse = total_db_mse / total_graphs
    avg_db_rmse = avg_db_mse ** 0.5

    return avg_norm_mse, avg_db_mae, avg_db_rmse


def save_training_curves(log_csv: Path, output_png: Path) -> None:
    """Save training curve plot."""
    df = pd.read_csv(log_csv)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(df["epoch"], df["train_norm_mse"], label="train_norm_mse")
    axes[0].plot(df["epoch"], df["val_norm_mse"], label="val_norm_mse")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Normalized MSE")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(df["epoch"], df["train_db_mae"], label="train_db_mae")
    axes[1].plot(df["epoch"], df["val_db_mae"], label="val_db_mae")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MAE in dB")
    axes[1].legend()
    axes[1].grid(True)

    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data-root", type=str, default="../product_family_data")
    parser.add_argument("--split-file", type=str, default="outputs/splits/random_seed42.json")
    parser.add_argument("--y-stats", type=str, default="outputs/y_stats/y_stats_train.npz")

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--node-feature-dim", type=int, default=47)

    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)

    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--huber-beta", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")

    parser.add_argument("--experiment-name", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)

    args = parser.parse_args()

    set_seed(args.seed)

    device = choose_device(args.device)
    output_dir = resolve_output_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}")
    print(f"Output directory: {output_dir.resolve()}")
    print(f"Using y stats: {args.y_stats}")

    normalizer = ChannelYNormalizer.from_npz(args.y_stats)

    if normalizer.channel_names != CHANNEL_NAMES:
        raise ValueError(f"Channel names mismatch: {normalizer.channel_names} != {CHANNEL_NAMES}")

    split_file = Path(args.split_file)
    split_dict = load_split(split_file)

    train_names = split_dict["train"]
    val_names = split_dict["val"]

    print(f"Using split file: {split_file.resolve()}")
    print(f"Train samples: {len(train_names)}")
    print(f"Val samples: {len(val_names)}")
    print(f"Node feature dim: {args.node_feature_dim}")

    train_dataset = TESIGraphDataset(
        data_root=args.data_root,
        sample_names=train_names,
        node_feature_dim=args.node_feature_dim,
        node_feature_policy="pad",
        verbose=True,
    )

    val_dataset = TESIGraphDataset(
        data_root=args.data_root,
        sample_names=val_names,
        node_feature_dim=args.node_feature_dim,
        node_feature_policy="pad",
        verbose=True,
    )

    print_summary("Train dataset summary:", train_dataset.get_summary())
    print_summary("Val dataset summary:", val_dataset.get_summary())

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    model = MinimalGraphRegressor(
        node_in_dim=args.node_feature_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        output_dim=OUTPUT_DIM,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    print("Model config:")
    print(f"  node_feature_dim: {args.node_feature_dim}")
    print(f"  hidden_dim: {args.hidden_dim}")
    print(f"  num_layers: {args.num_layers}")
    print(f"  output_dim: {OUTPUT_DIM}")
    print(f"  trainable parameter count: {count_parameters(model)}")
    print("Normalizer:")
    for name, mean, std in zip(CHANNEL_NAMES, normalizer.channel_mean, normalizer.channel_std):
        print(f"  {name}: mean={mean:.6f}, std={std:.6f}")

    config = vars(args).copy()
    config["channel_names"] = CHANNEL_NAMES
    config["output_dim"] = OUTPUT_DIM
    config["normalization"] = normalizer.to_dict()

    save_json(config, output_dir / "config.json")
    save_json(split_dict, output_dir / "split_used.json")

    log_rows = []
    best_val_norm_mse = float("inf")
    best_epoch = -1

    for epoch in range(1, args.epochs + 1):
        train_norm_mse, train_db_mae = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            normalizer=normalizer,
            device=device,
            args=args,
        )

        val_norm_mse, val_db_mae, val_db_rmse = evaluate_one_epoch(
            model=model,
            loader=val_loader,
            normalizer=normalizer,
            device=device,
        )

        row = {
            "epoch": epoch,
            "train_norm_mse": train_norm_mse,
            "train_db_mae": train_db_mae,
            "val_norm_mse": val_norm_mse,
            "val_db_mae": val_db_mae,
            "val_db_rmse": val_db_rmse,
        }
        log_rows.append(row)

        print(
            f"Epoch {epoch:03d}/{args.epochs:03d} | "
            f"train_norm_mse={train_norm_mse:.6f} | "
            f"train_db_mae={train_db_mae:.6f} | "
            f"val_norm_mse={val_norm_mse:.6f} | "
            f"val_db_mae={val_db_mae:.6f} | "
            f"val_db_rmse={val_db_rmse:.6f}"
        )

        checkpoint = {
            "model_state_dict": model.state_dict(),
            "config": config,
            "node_feature_dim": args.node_feature_dim,
            "output_dim": OUTPUT_DIM,
            "channel_names": CHANNEL_NAMES,
            "normalization": normalizer.to_dict(),
            "y_stats_path": str(args.y_stats),
            "split_file": str(split_file),
            "train_sample_names": train_names,
            "val_sample_names": val_names,
            "best_val_norm_mse": best_val_norm_mse,
            "epoch": epoch,
        }

        if val_norm_mse < best_val_norm_mse:
            best_val_norm_mse = val_norm_mse
            best_epoch = epoch
            checkpoint["best_val_norm_mse"] = best_val_norm_mse
            torch.save(checkpoint, output_dir / "best_model.pt")

    last_checkpoint = {
        "model_state_dict": model.state_dict(),
        "config": config,
        "node_feature_dim": args.node_feature_dim,
        "output_dim": OUTPUT_DIM,
        "channel_names": CHANNEL_NAMES,
        "normalization": normalizer.to_dict(),
        "y_stats_path": str(args.y_stats),
        "split_file": str(split_file),
        "train_sample_names": train_names,
        "val_sample_names": val_names,
        "best_val_norm_mse": best_val_norm_mse,
        "epoch": args.epochs,
    }
    torch.save(last_checkpoint, output_dir / "last_model.pt")

    log_csv = output_dir / "train_log.csv"
    pd.DataFrame(log_rows).to_csv(log_csv, index=False)

    save_training_curves(log_csv, output_dir / "training_curves.png")

    # Keep a copy of the y stats used by this run.
    y_stats_path = Path(args.y_stats)
    if y_stats_path.exists():
        shutil.copy2(y_stats_path, output_dir / y_stats_path.name)

    print("Normalized Huber training completed.")
    print(f"Best val normalized MSE: {best_val_norm_mse:.6f}")
    print(f"Best epoch: {best_epoch}")
    print(f"Best checkpoint: {output_dir / 'best_model.pt'}")


if __name__ == "__main__":
    main()
