"""Evaluate a saved MinimalGraphRegressor checkpoint on graph/.s4p samples."""

from __future__ import annotations

import argparse
import json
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
    parser = argparse.ArgumentParser(description="Evaluate the minimal TE SI baseline.")
    parser.add_argument("--data-root", type=Path, default=Path("../product_family_data"))
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/minimal_baseline/best_model.pt"))
    parser.add_argument("--max-samples", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--split-file", type=Path, default=None)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test", "all"])
    parser.add_argument("--experiment-name", type=str, default=None)
    parser.add_argument(
        "--node-feature-dim",
        type=int,
        default=None,
        help="Override checkpoint node_feature_dim. Use 47 for full-data models if needed.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Evaluation output directory. Overrides --experiment-name.",
    )
    parser.add_argument("--num-plot-samples", type=int, default=5)
    return parser.parse_args()


def suppress_known_sklearn_warning() -> None:
    """Suppress only the known scaler version warning from graph_data.pt."""
    try:
        from sklearn.exceptions import InconsistentVersionWarning
    except Exception:
        return
    warnings.filterwarnings("ignore", category=InconsistentVersionWarning)


def resolve_project_path(path: Path) -> Path:
    """Resolve relative paths from the project root."""
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def resolve_eval_output_dir(output_dir: Path | None, experiment_name: str | None, split_name: str) -> Path:
    """Resolve output directory for evaluation artifacts."""
    if output_dir is None and experiment_name is not None:
        return PROJECT_ROOT / "outputs" / "experiments" / experiment_name / f"eval_{split_name}"
    if output_dir is None:
        return PROJECT_ROOT / "outputs" / "minimal_baseline_eval"
    return resolve_project_path(output_dir)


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


def find_valid_graph_paths(data_root: Path, max_samples: int | None) -> list[Path]:
    """Find graph_data.pt files whose folder also contains at least one .s4p."""
    graph_paths = []
    for graph_pt_path in sorted(data_root.rglob("graph_data.pt")):
        if sorted(graph_pt_path.parent.glob("*.s4p")):
            graph_paths.append(graph_pt_path)
        if max_samples is not None and len(graph_paths) >= max_samples:
            break
    return graph_paths


def load_pyg_data(graph_pt_path: Path, torch):
    """Load graph_data.pt and return raw['data'] when present."""
    raw = torch.load(graph_pt_path, map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "data" in raw:
        return raw["data"]
    return raw


def auto_detect_node_feature_dim(data_root: Path, max_samples: int | None, torch) -> int:
    """Scan selected samples and return the maximum node feature dimension."""
    graph_paths = find_valid_graph_paths(data_root, max_samples)
    if not graph_paths:
        raise FileNotFoundError(f"No valid graph_data.pt + .s4p samples found under {data_root}")

    dims = []
    for graph_pt_path in graph_paths:
        data = load_pyg_data(graph_pt_path, torch)
        if not hasattr(data, "x"):
            raise TypeError(f"Missing x in {graph_pt_path}")
        dims.append(int(data.x.shape[1]))

    max_dim = max(dims)
    print(f"Auto detected node_feature_dim: {max_dim}")
    return max_dim


def choose_node_feature_dim(args, checkpoint: dict, data_root: Path, torch) -> int:
    """Choose node_feature_dim from user override, checkpoint, or auto scan."""
    if args.node_feature_dim is not None:
        print(f"Using user provided node_feature_dim: {args.node_feature_dim}")
        return args.node_feature_dim

    checkpoint_dim = checkpoint.get("node_feature_dim", checkpoint.get("node_in_dim"))
    if checkpoint_dim is not None:
        print(f"Using checkpoint node_feature_dim: {checkpoint_dim}")
        return int(checkpoint_dim)

    return auto_detect_node_feature_dim(data_root, args.max_samples, torch)


def select_split_sample_names(split_dict: dict, split_name: str) -> list[str]:
    """Select sample names for train/val/test/all evaluation."""
    if split_name == "all":
        return split_dict["train"] + split_dict["val"] + split_dict["test"]
    return split_dict[split_name]


def validate_checkpoint_channels(checkpoint: dict, expected_channel_names: list[str]) -> list[str]:
    """Ensure checkpoint channel names do not violate the fixed label contract."""
    checkpoint_channel_names = checkpoint.get("channel_names", expected_channel_names)
    if checkpoint_channel_names != expected_channel_names:
        raise ValueError(
            "Checkpoint channel_names do not match constants.CHANNEL_NAMES. "
            f"Expected {expected_channel_names}, got {checkpoint_channel_names}"
        )
    return list(checkpoint_channel_names)


def collect_predictions(model, loader, device, torch, unflatten_label) -> tuple[np.ndarray, np.ndarray]:
    """Run model on all batches and collect [N, 300, 4] predictions and labels."""
    pred_curves = []
    true_curves = []

    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred = model(batch)

            if tuple(pred.shape) != tuple(batch.y.shape):
                raise RuntimeError(
                    f"Prediction shape {tuple(pred.shape)} does not match y shape {tuple(batch.y.shape)}"
                )

            pred_np = pred.detach().cpu().numpy()
            true_np = batch.y.detach().cpu().numpy()

            for row_index in range(pred_np.shape[0]):
                pred_curves.append(unflatten_label(pred_np[row_index]))
                true_curves.append(unflatten_label(true_np[row_index]))

    return np.stack(pred_curves, axis=0), np.stack(true_curves, axis=0)


def save_metrics(metrics_path: Path, metrics: dict) -> None:
    """Save metrics dictionary as pretty JSON."""
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(make_json_safe(metrics), file, indent=2)


def save_eval_config(config_path: Path, payload: dict) -> None:
    """Save evaluation configuration as JSON."""
    with config_path.open("w", encoding="utf-8") as file:
        json.dump(make_json_safe(payload), file, indent=2)


def save_prediction_plots(
    output_dir: Path,
    pred_curves: np.ndarray,
    true_curves: np.ndarray,
    channel_names: list[str],
    frequency_ghz: np.ndarray,
    num_plot_samples: int,
) -> None:
    """Save prediction-vs-true plots for the first few samples."""
    import matplotlib.pyplot as plt

    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    num_samples = min(num_plot_samples, pred_curves.shape[0])
    for sample_index in range(num_samples):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
        axes = axes.ravel()

        for channel_index, channel_name in enumerate(channel_names):
            ax = axes[channel_index]
            ax.plot(frequency_ghz, true_curves[sample_index, :, channel_index], label="true")
            ax.plot(frequency_ghz, pred_curves[sample_index, :, channel_index], label="pred")
            ax.set_title(channel_name)
            ax.set_xlabel("Frequency (GHz)")
            ax.set_ylabel("Loss (dB)")
            ax.grid(True, alpha=0.3)
            ax.legend()

        fig.suptitle(f"sample_{sample_index:03d}")
        fig.tight_layout()
        fig.savefig(plot_dir / f"sample_{sample_index:03d}.png", dpi=150)
        plt.close(fig)


def main() -> None:
    """Run minimal baseline evaluation."""
    args = parse_args()
    suppress_known_sklearn_warning()

    try:
        import torch
        from torch_geometric.loader import DataLoader
    except ImportError as exc:
        print("[MISSING] torch and torch_geometric are required for evaluation.")
        print("          pip install -r requirements-torch-cpu.txt")
        print("          pip install torch_geometric")
        print(f"          {exc}")
        return

    from te_si_baseline.constants import CHANNEL_NAMES, NUM_CHANNELS, NUM_FREQ_POINTS, OUTPUT_DIM
    from te_si_baseline.dataset import TESIGraphDataset
    from te_si_baseline.labels import make_frequency_grid, unflatten_label
    from te_si_baseline.metrics import channel_metrics, mae_np, mse_np, rmse_np
    from te_si_baseline.model import MinimalGraphRegressor
    from te_si_baseline.splits import load_split

    data_root = args.data_root.resolve()
    checkpoint_path = resolve_project_path(args.checkpoint).resolve()
    output_split_name = args.split if args.split_file is not None else "all"
    output_dir = resolve_eval_output_dir(args.output_dir, args.experiment_name, output_split_name).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    channel_names = validate_checkpoint_channels(checkpoint, CHANNEL_NAMES)
    node_feature_dim = choose_node_feature_dim(args, checkpoint, data_root, torch)

    split_file_path = resolve_project_path(args.split_file).resolve() if args.split_file is not None else None
    split_name = args.split if split_file_path is not None else None
    sample_names = None
    if split_file_path is not None:
        split_dict = load_split(split_file_path)
        sample_names = select_split_sample_names(split_dict, args.split)
        print(f"Using split file: {split_file_path}")
        print(f"Evaluating split: {args.split}")
        print(f"Split sample count: {len(sample_names)}")

    config = checkpoint.get("config", {})
    hidden_dim = int(config.get("hidden_dim", 64))
    num_layers = int(config.get("num_layers", 3))
    dropout = float(config.get("dropout", 0.1))
    checkpoint_output_dim = int(checkpoint.get("output_dim", OUTPUT_DIM))
    if checkpoint_output_dim != OUTPUT_DIM:
        raise ValueError(f"Checkpoint output_dim {checkpoint_output_dim} != constants.OUTPUT_DIM {OUTPUT_DIM}")

    dataset = TESIGraphDataset(
        data_root=data_root,
        max_samples=None if sample_names is not None else args.max_samples,
        verbose=True,
        node_feature_dim=node_feature_dim,
        node_feature_policy="pad",
        sample_names=sample_names,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MinimalGraphRegressor(
        node_in_dim=node_feature_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        output_dim=OUTPUT_DIM,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    pred_curves, true_curves = collect_predictions(model, loader, device, torch, unflatten_label)
    expected_curve_shape_tail = (NUM_FREQ_POINTS, NUM_CHANNELS)
    if pred_curves.shape[1:] != expected_curve_shape_tail:
        raise ValueError(f"Expected curve shape tail {expected_curve_shape_tail}, got {pred_curves.shape[1:]}")

    overall_mse = mse_np(pred_curves, true_curves)
    overall_mae = mae_np(pred_curves, true_curves)
    overall_rmse = rmse_np(pred_curves, true_curves)
    per_channel_metrics = channel_metrics(pred_curves, true_curves, channel_names)

    metrics = {
        "overall_mse": overall_mse,
        "overall_mae": overall_mae,
        "overall_rmse": overall_rmse,
        "per_channel_metrics": per_channel_metrics,
        "overall": {
            "mse": overall_mse,
            "mae": overall_mae,
            "rmse": overall_rmse,
        },
        "per_channel": per_channel_metrics,
        "channel_names": channel_names,
        "node_feature_dim": node_feature_dim,
        "checkpoint": str(checkpoint_path),
        "split_file": str(split_file_path) if split_file_path is not None else None,
        "split": split_name,
        "evaluated_sample_count": int(pred_curves.shape[0]),
    }

    metrics_path = output_dir / "metrics.json"
    save_metrics(metrics_path, metrics)
    save_eval_config(
        output_dir / "eval_config.json",
        {
            "args": vars(args),
            "data_root": str(data_root),
            "checkpoint": str(checkpoint_path),
            "output_dir": str(output_dir),
            "node_feature_dim": node_feature_dim,
            "channel_names": channel_names,
            "split_file": str(split_file_path) if split_file_path is not None else None,
            "split": split_name,
            "evaluated_sample_count": int(pred_curves.shape[0]),
        },
    )

    np.savez(
        output_dir / "predictions.npz",
        pred_curves=pred_curves,
        true_curves=true_curves,
        channel_names=np.array(channel_names),
    )

    frequency_ghz = make_frequency_grid()
    save_prediction_plots(output_dir, pred_curves, true_curves, channel_names, frequency_ghz, args.num_plot_samples)

    print("Evaluation completed.")
    if split_name is not None:
        print(f"Evaluating split: {split_name}")
    print(f"Evaluated samples: {pred_curves.shape[0]}")
    print(f"Overall MAE: {overall_mae:.6g}")
    print(f"Overall RMSE: {overall_rmse:.6g}")
    print(f"Metrics saved to: {metrics_path}")


if __name__ == "__main__":
    main()
