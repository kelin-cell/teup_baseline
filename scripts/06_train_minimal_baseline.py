"""Train the minimal baseline and save only logs plus checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import warnings
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def parse_args() -> argparse.Namespace:
    """Read command line arguments."""
    parser = argparse.ArgumentParser(description="Train the minimal TE SI baseline.")
    parser.add_argument("--data-root", type=Path, default=Path("../product_family_data"))
    parser.add_argument("--max-samples", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--experiment-name", type=str, default=None)
    parser.add_argument(
        "--split-file",
        type=Path,
        default=None,
        help="Optional fixed split JSON. Uses train and val from this file.",
    )
    parser.add_argument(
        "--node-feature-dim",
        type=int,
        default=None,
        help="Pad all node features to this dim. If omitted, auto-detect max dim.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for train_log.csv and checkpoints. Overrides --experiment-name.",
    )
    return parser.parse_args()


def suppress_known_sklearn_warning() -> None:
    """Suppress only the known scaler version warning from graph_data.pt."""
    try:
        from sklearn.exceptions import InconsistentVersionWarning
    except Exception:
        return
    warnings.filterwarnings("ignore", category=InconsistentVersionWarning)


def set_seed(seed: int, torch) -> None:
    """Set random seeds for repeatable small experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(device_arg: str, torch):
    """Choose cpu or cuda."""
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    device = torch.device(device_arg)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested cuda device, but torch.cuda.is_available() is False.")
    return device


def resolve_output_dir(output_dir: Path | None, experiment_name: str | None = None) -> Path:
    """Resolve output dir from explicit path, experiment name, or legacy default."""
    if output_dir is None and experiment_name is not None:
        return PROJECT_ROOT / "outputs" / "experiments" / experiment_name / "train"
    if output_dir is None:
        return PROJECT_ROOT / "outputs" / "minimal_baseline"
    if output_dir.is_absolute():
        return output_dir
    return PROJECT_ROOT / output_dir


def make_json_safe(value):
    """Convert Paths and containers to JSON-safe values."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: make_json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [make_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [make_json_safe(item) for item in value]
    return value


def save_json(path: Path, payload: dict) -> None:
    """Save a dictionary as readable JSON."""
    with path.open("w", encoding="utf-8") as file:
        json.dump(make_json_safe(payload), file, indent=2)


def find_valid_graph_paths(data_root: Path, max_samples: int | None) -> list[Path]:
    """Find graph_data.pt files whose folder also contains at least one .s4p."""
    graph_paths = []
    for graph_pt_path in sorted(data_root.rglob("graph_data.pt")):
        if sorted(graph_pt_path.parent.glob("*.s4p")):
            graph_paths.append(graph_pt_path)
        if max_samples is not None and len(graph_paths) >= max_samples:
            break
    return graph_paths


def find_graph_paths_for_sample_names(data_root: Path, sample_names: list[str]) -> list[Path]:
    """Find graph_data.pt paths for a fixed list of sample names."""
    requested = set(sample_names)
    graph_paths = []
    for graph_pt_path in sorted(data_root.rglob("graph_data.pt")):
        sample_dir = graph_pt_path.parent
        if sample_dir.name in requested and sorted(sample_dir.glob("*.s4p")):
            graph_paths.append(graph_pt_path)
    return graph_paths


def load_pyg_data(graph_pt_path: Path, torch):
    """Load graph_data.pt and return raw['data'] when present."""
    raw = torch.load(graph_pt_path, map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "data" in raw:
        return raw["data"]
    return raw


def auto_detect_node_feature_dim(data_root: Path, max_samples: int | None, torch) -> int:
    """Scan selected valid samples and return max data.x feature dimension."""
    graph_paths = find_valid_graph_paths(data_root, max_samples)
    if not graph_paths:
        raise FileNotFoundError(f"No valid graph_data.pt + .s4p samples found under {data_root}")

    feature_dims = []
    for graph_pt_path in graph_paths:
        data = load_pyg_data(graph_pt_path, torch)
        if not hasattr(data, "x"):
            raise TypeError(f"Missing x in {graph_pt_path}")
        feature_dims.append(int(data.x.shape[1]))

    max_dim = max(feature_dims)
    unique_dims = sorted(set(feature_dims))
    print(f"Scanned node feature dims: {unique_dims}")
    print(f"Auto detected node_feature_dim: {max_dim}")
    if len(unique_dims) > 1:
        print("WARNING: multiple node feature dimensions found. Padding smaller dims to max_dim.")
    return max_dim


def auto_detect_node_feature_dim_from_names(data_root: Path, sample_names: list[str], torch) -> int:
    """Auto-detect max node feature dimension from fixed split sample names."""
    graph_paths = find_graph_paths_for_sample_names(data_root, sample_names)
    if not graph_paths:
        raise FileNotFoundError("No graph_data.pt files found for split train+val sample names.")

    feature_dims = []
    for graph_pt_path in graph_paths:
        data = load_pyg_data(graph_pt_path, torch)
        if not hasattr(data, "x"):
            raise TypeError(f"Missing x in {graph_pt_path}")
        feature_dims.append(int(data.x.shape[1]))

    max_dim = max(feature_dims)
    unique_dims = sorted(set(feature_dims))
    print(f"Scanned split train+val node feature dims: {unique_dims}")
    print(f"Auto detected node_feature_dim: {max_dim}")
    if len(unique_dims) > 1:
        print("WARNING: multiple node feature dimensions found. Padding smaller dims to max_dim.")
    return max_dim


def split_dataset(dataset, val_ratio: float, seed: int, torch):
    """Split dataset into train and validation subsets, both non-empty."""
    num_samples = len(dataset)
    if num_samples < 2:
        raise ValueError("Need at least 2 valid samples to create train/val split.")

    raw_val_size = int(round(num_samples * val_ratio))
    val_size = max(1, raw_val_size)
    val_size = min(val_size, num_samples - 1)
    train_size = num_samples - val_size

    generator = torch.Generator().manual_seed(seed)
    return torch.utils.data.random_split(dataset, [train_size, val_size], generator=generator)


def check_prediction_shape(pred, target) -> None:
    """Fail clearly if model output and target shape differ."""
    if tuple(pred.shape) != tuple(target.shape):
        raise RuntimeError(
            f"Prediction shape {tuple(pred.shape)} does not match target shape {tuple(target.shape)}"
        )


def check_batch_node_dim(batch, node_feature_dim: int) -> None:
    """Fail clearly if a batch still has the wrong node feature dimension."""
    current_dim = int(batch.x.shape[1])
    if current_dim != node_feature_dim:
        raise RuntimeError(
            f"batch.x feature dim {current_dim} does not match node_feature_dim={node_feature_dim}"
        )


def run_train_epoch(model, loader, optimizer, device, node_feature_dim: int, torch, F) -> tuple[float, float]:
    """Run one training epoch and return average MSE plus MAE."""
    model.train()
    total_graphs = 0
    total_mse = 0.0
    total_mae = 0.0

    for batch in loader:
        batch = batch.to(device)
        check_batch_node_dim(batch, node_feature_dim)
        pred = model(batch)
        check_prediction_shape(pred, batch.y)

        loss = F.mse_loss(pred, batch.y)
        mae = F.l1_loss(pred, batch.y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_graphs += batch.num_graphs
        total_mse += loss.item() * batch.num_graphs
        total_mae += mae.item() * batch.num_graphs

    return total_mse / total_graphs, total_mae / total_graphs


def run_val_epoch(model, loader, device, node_feature_dim: int, torch, F) -> tuple[float, float]:
    """Run one validation epoch and return average MSE plus MAE."""
    model.eval()
    total_graphs = 0
    total_mse = 0.0
    total_mae = 0.0

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            check_batch_node_dim(batch, node_feature_dim)
            pred = model(batch)
            check_prediction_shape(pred, batch.y)

            loss = F.mse_loss(pred, batch.y)
            mae = F.l1_loss(pred, batch.y)

            total_graphs += batch.num_graphs
            total_mse += loss.item() * batch.num_graphs
            total_mae += mae.item() * batch.num_graphs

    return total_mse / total_graphs, total_mae / total_graphs


def save_train_log(log_rows: list[dict], log_path: Path) -> None:
    """Save epoch metrics to CSV."""
    fieldnames = ["epoch", "train_mse", "train_mae", "val_mse", "val_mae"]
    with log_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(log_rows)


def save_training_curves(log_rows: list[dict], output_path: Path) -> None:
    """Save train/val MSE and MAE curves as a PNG file."""
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in log_rows]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(epochs, [row["train_mse"] for row in log_rows], label="train_mse")
    axes[0].plot(epochs, [row["val_mse"] for row in log_rows], label="val_mse")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, [row["train_mae"] for row in log_rows], label="train_mae")
    axes[1].plot(epochs, [row["val_mae"] for row in log_rows], label="val_mae")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MAE")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_checkpoint(
    checkpoint_path: Path,
    model,
    args: argparse.Namespace,
    node_feature_dim: int,
    output_dim: int,
    channel_names: list[str],
    best_val_mse: float,
    epoch: int,
    torch,
    split_file: str | None = None,
    train_sample_names: list[str] | None = None,
    val_sample_names: list[str] | None = None,
) -> None:
    """Save model weights and the training contract."""
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "config": vars(args),
        "node_in_dim": node_feature_dim,
        "node_feature_dim": node_feature_dim,
        "channel_names": channel_names,
        "output_dim": output_dim,
        "best_val_mse": best_val_mse,
        "epoch": epoch,
        "split_file": split_file,
        "train_sample_names": train_sample_names,
        "val_sample_names": val_sample_names,
    }
    torch.save(checkpoint, checkpoint_path)


def print_dataset_summary(dataset) -> None:
    """Print dataset summary."""
    summary = dataset.get_summary()
    print("Dataset summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")


def main() -> None:
    """Run the minimal training loop."""
    args = parse_args()
    suppress_known_sklearn_warning()

    try:
        import torch
        import torch.nn.functional as F
        from torch_geometric.loader import DataLoader
    except ImportError as exc:
        print("[MISSING] torch and torch_geometric are required for training.")
        print("          pip install -r requirements-torch-cpu.txt")
        print("          pip install torch_geometric")
        print(f"          {exc}")
        return

    try:
        from te_si_baseline.constants import CHANNEL_NAMES, OUTPUT_DIM
        from te_si_baseline.dataset import TESIGraphDataset
        from te_si_baseline.model import MinimalGraphRegressor, count_parameters
        from te_si_baseline.splits import load_split
    except ImportError as exc:
        print("[MISSING] Failed to import local modules or their dependencies.")
        print(f"          {exc}")
        return

    set_seed(args.seed, torch)
    device = choose_device(args.device, torch)
    data_root = args.data_root.resolve()
    output_dir = resolve_output_dir(args.output_dir, args.experiment_name).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}")
    print(f"Output directory: {output_dir}")

    split_file_path = resolve_output_dir(args.split_file).resolve() if args.split_file is not None else None
    split_dict = load_split(split_file_path) if split_file_path is not None else None
    train_sample_names = split_dict["train"] if split_dict is not None else None
    val_sample_names = split_dict["val"] if split_dict is not None else None

    if args.node_feature_dim is None:
        if split_dict is not None:
            node_feature_dim = auto_detect_node_feature_dim_from_names(
                data_root, train_sample_names + val_sample_names, torch
            )
        else:
            node_feature_dim = auto_detect_node_feature_dim(data_root, args.max_samples, torch)
    else:
        node_feature_dim = args.node_feature_dim
        print(f"Using user provided node_feature_dim: {node_feature_dim}")

    if split_dict is not None:
        print(f"Using split file: {split_file_path}")
        print(f"Train samples: {len(train_sample_names)}")
        print(f"Val samples: {len(val_sample_names)}")
        train_dataset = TESIGraphDataset(
            data_root=data_root,
            max_samples=None,
            verbose=True,
            node_feature_dim=node_feature_dim,
            node_feature_policy="pad",
            sample_names=train_sample_names,
        )
        val_dataset = TESIGraphDataset(
            data_root=data_root,
            max_samples=None,
            verbose=True,
            node_feature_dim=node_feature_dim,
            node_feature_policy="pad",
            sample_names=val_sample_names,
        )
        print("Train dataset summary:")
        print_dataset_summary(train_dataset)
        print("Val dataset summary:")
        print_dataset_summary(val_dataset)
    else:
        dataset = TESIGraphDataset(
            data_root=data_root,
            max_samples=args.max_samples,
            verbose=True,
            node_feature_dim=node_feature_dim,
            node_feature_policy="pad",
        )
        print_dataset_summary(dataset)
        train_dataset, val_dataset = split_dataset(dataset, args.val_ratio, args.seed, torch)

    print(f"Train size: {len(train_dataset)}")
    print(f"Val size: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    model = MinimalGraphRegressor(
        node_in_dim=node_feature_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        output_dim=OUTPUT_DIM,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    print("Model config:")
    print(f"  node_feature_dim: {node_feature_dim}")
    print(f"  hidden_dim: {args.hidden_dim}")
    print(f"  num_layers: {args.num_layers}")
    print(f"  output_dim: {OUTPUT_DIM}")
    print(f"  trainable parameter count: {count_parameters(model)}")

    best_val_mse = float("inf")
    best_checkpoint_path = output_dir / "best_model.pt"
    last_checkpoint_path = output_dir / "last_model.pt"
    log_path = output_dir / "train_log.csv"
    log_rows: list[dict] = []

    config_payload = {
        "args": vars(args),
        "data_root": str(data_root),
        "output_dir": str(output_dir),
        "node_feature_dim": node_feature_dim,
        "channel_names": CHANNEL_NAMES,
        "output_dim": OUTPUT_DIM,
        "split_file": str(split_file_path) if split_file_path is not None else None,
        "train_sample_names": train_sample_names,
        "val_sample_names": val_sample_names,
    }
    save_json(output_dir / "config.json", config_payload)
    if split_dict is not None:
        save_json(output_dir / "split_used.json", split_dict)

    for epoch in range(1, args.epochs + 1):
        train_mse, train_mae = run_train_epoch(
            model, train_loader, optimizer, device, node_feature_dim, torch, F
        )
        val_mse, val_mae = run_val_epoch(model, val_loader, device, node_feature_dim, torch, F)

        log_rows.append(
            {
                "epoch": epoch,
                "train_mse": train_mse,
                "train_mae": train_mae,
                "val_mse": val_mse,
                "val_mae": val_mae,
            }
        )
        save_train_log(log_rows, log_path)

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            save_checkpoint(
                best_checkpoint_path,
                model,
                args,
                node_feature_dim,
                OUTPUT_DIM,
                CHANNEL_NAMES,
                best_val_mse,
                epoch,
                torch,
                str(split_file_path) if split_file_path is not None else None,
                train_sample_names,
                val_sample_names,
            )

        print(
            f"Epoch {epoch:03d}/{args.epochs:03d} | "
            f"train_mse={train_mse:.6g} | "
            f"train_mae={train_mae:.6g} | "
            f"val_mse={val_mse:.6g} | "
            f"val_mae={val_mae:.6g}"
        )

    save_checkpoint(
        last_checkpoint_path,
        model,
        args,
        node_feature_dim,
        OUTPUT_DIM,
        CHANNEL_NAMES,
        best_val_mse,
        args.epochs,
        torch,
        str(split_file_path) if split_file_path is not None else None,
        train_sample_names,
        val_sample_names,
    )
    save_training_curves(log_rows, output_dir / "training_curves.png")

    print("Training completed.")
    print(f"Best val MSE: {best_val_mse:.6g}")
    print(f"Best checkpoint: {best_checkpoint_path}")


if __name__ == "__main__":
    main()
