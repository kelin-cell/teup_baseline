from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch_geometric.loader import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from te_si_baseline.dataset10 import TESIGraphDataset10  # noqa: E402
from te_si_baseline.labels10 import (  # noqa: E402
    CHANNEL10_NAMES,
    FREQ_START_GHZ_10,
    FREQ_STOP_GHZ_10,
    NUM_CHANNELS_10,
    NUM_FREQ_POINTS_10,
    OUTPUT_DIM_10,
)
from te_si_baseline.model import MinimalGraphRegressor  # noqa: E402
from te_si_baseline.normalization10 import ChannelYNormalizer10  # noqa: E402
from te_si_baseline.splits import load_split  # noqa: E402


def choose_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def resolve_output_dir(args) -> Path:
    if args.output_dir is not None:
        return Path(args.output_dir)

    if args.experiment_name is not None:
        return Path("outputs") / "experiments" / args.experiment_name / f"eval_{args.split}"

    return Path("outputs") / "company10_eval"


def save_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def make_frequency_grid() -> np.ndarray:
    return np.linspace(FREQ_START_GHZ_10, FREQ_STOP_GHZ_10, NUM_FREQ_POINTS_10)


def basic_error_metrics(pred: np.ndarray, true: np.ndarray) -> dict:
    err = pred - true
    mse = float(np.mean(err ** 2))
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(mse))
    return {"mse": mse, "mae": mae, "rmse": rmse}


def relative_error_percent(pred: np.ndarray, true: np.ndarray, offset: float = 5.0) -> np.ndarray:
    return np.abs(pred - true) / (np.abs(true) + offset) * 100.0


def summarize_values(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=float).reshape(-1)
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "q1": float(np.percentile(values, 25)),
        "median": float(np.percentile(values, 50)),
        "q3": float(np.percentile(values, 75)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def channel_metrics(pred: np.ndarray, true: np.ndarray, channel_names: list[str]) -> dict:
    result = {}
    rel = relative_error_percent(pred, true)

    for c, name in enumerate(channel_names):
        result[name] = {
            **basic_error_metrics(pred[:, :, c], true[:, :, c]),
            "relative_error_percent": summarize_values(rel[:, :, c]),
        }

    return result


def plot_prediction_sample(freq, pred_curve, true_curve, output_path, title):
    fig, axes = plt.subplots(5, 2, figsize=(14, 14), sharex=True)
    axes = axes.reshape(-1)

    for c, name in enumerate(CHANNEL10_NAMES):
        ax = axes[c]
        ax.plot(freq, true_curve[:, c], label="true")
        ax.plot(freq, pred_curve[:, c], label="pred")
        ax.set_title(name)
        ax.set_ylabel("dB")
        ax.grid(True)
        ax.legend()

    for ax in axes[-2:]:
        ax.set_xlabel("Frequency (GHz)")

    fig.suptitle(title)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def evaluate(model, loader, normalizer, device):
    model.eval()

    pred_curves = []
    true_curves = []

    for batch in loader:
        batch = batch.to(device)

        pred_norm = model(batch)
        pred_db = normalizer.denormalize_flat_torch(pred_norm)

        if pred_db.shape != batch.y.shape:
            raise ValueError(f"pred_db shape {tuple(pred_db.shape)} != y shape {tuple(batch.y.shape)}")

        pred_curve = pred_db.detach().cpu().numpy().reshape(-1, NUM_FREQ_POINTS_10, NUM_CHANNELS_10)
        true_curve = batch.y.detach().cpu().numpy().reshape(-1, NUM_FREQ_POINTS_10, NUM_CHANNELS_10)

        pred_curves.append(pred_curve)
        true_curves.append(true_curve)

    pred_curves = np.concatenate(pred_curves, axis=0)
    true_curves = np.concatenate(true_curves, axis=0)

    return pred_curves, true_curves


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data-root", type=str, default="../product_family_data")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split-file", type=str, default="outputs/splits/random_seed42.json")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test", "all"])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--node-feature-dim", type=int, default=47)
    parser.add_argument("--y-stats", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--experiment-name", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--num-plot-samples", type=int, default=5)

    args = parser.parse_args()

    device = choose_device(args.device)
    output_dir = resolve_output_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = Path(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    ckpt_channels = checkpoint.get("channel_names", None)
    if ckpt_channels != CHANNEL10_NAMES:
        raise ValueError(f"Channel names mismatch. Expected {CHANNEL10_NAMES}, got {ckpt_channels}")

    config = checkpoint.get("config", {})
    hidden_dim = int(config.get("hidden_dim", 64))
    num_layers = int(config.get("num_layers", 3))
    dropout = float(config.get("dropout", 0.1))

    if args.y_stats is not None:
        y_stats_path = Path(args.y_stats)
    else:
        y_stats_path = Path(checkpoint.get("y_stats_path", "outputs/y_stats10/y_stats10_train.npz"))

    normalizer = ChannelYNormalizer10.from_npz(y_stats_path)

    split_dict = load_split(args.split_file)

    if args.split == "all":
        sample_names = split_dict["train"] + split_dict["val"] + split_dict["test"]
    else:
        sample_names = split_dict[args.split]

    print(f"Device: {device}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Using y stats: {y_stats_path}")
    print(f"Using split file: {Path(args.split_file).resolve()}")
    print(f"Evaluating split: {args.split}")
    print(f"Split sample count: {len(sample_names)}")
    print(f"Node feature dim: {args.node_feature_dim}")
    print("Task: company-style 10-channel SI prediction")
    print("Label sign: negative dB = 20 * log10(abs(Sij))")

    dataset = TESIGraphDataset10(
        data_root=args.data_root,
        sample_names=sample_names,
        node_feature_dim=args.node_feature_dim,
        node_feature_policy="pad",
        verbose=True,
    )

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    model = MinimalGraphRegressor(
        node_in_dim=args.node_feature_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        output_dim=OUTPUT_DIM_10,
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])

    pred_curves, true_curves = evaluate(
        model=model,
        loader=loader,
        normalizer=normalizer,
        device=device,
    )

    overall = basic_error_metrics(pred_curves, true_curves)
    rel = relative_error_percent(pred_curves, true_curves)
    per_channel = channel_metrics(pred_curves, true_curves, CHANNEL10_NAMES)

    metrics = {
        "checkpoint": str(checkpoint_path),
        "split_file": str(args.split_file),
        "split": args.split,
        "evaluated_sample_count": int(pred_curves.shape[0]),
        "node_feature_dim": args.node_feature_dim,
        "channel_names": CHANNEL10_NAMES,
        "output_dim": OUTPUT_DIM_10,
        "label_sign": "negative dB = 20 * log10(abs(Sij))",
        "normalization": normalizer.to_dict(),
        "overall_mse": overall["mse"],
        "overall_mae": overall["mae"],
        "overall_rmse": overall["rmse"],
        "relative_error_percent": summarize_values(rel),
        "per_channel_metrics": per_channel,
    }

    save_json(metrics, output_dir / "metrics.json")
    save_json(vars(args), output_dir / "eval_config.json")

    np.savez(
        output_dir / "predictions.npz",
        pred_curves=pred_curves,
        true_curves=true_curves,
        channel_names=np.array(CHANNEL10_NAMES),
    )

    freq = make_frequency_grid()
    plot_dir = output_dir / "plots"

    n_plot = min(args.num_plot_samples, pred_curves.shape[0])
    for i in range(n_plot):
        plot_prediction_sample(
            freq=freq,
            pred_curve=pred_curves[i],
            true_curve=true_curves[i],
            output_path=plot_dir / f"sample_{i:03d}.png",
            title=f"{args.split} sample {i}",
        )

    print("10-channel evaluation completed.")
    print(f"Evaluating split: {args.split}")
    print(f"Evaluated samples: {pred_curves.shape[0]}")
    print(f"Overall MAE: {overall['mae']:.6f}")
    print(f"Overall RMSE: {overall['rmse']:.6f}")
    print(f"Mean Relative Error (%): {metrics['relative_error_percent']['mean']:.6f}")
    print(f"Relative Error Q1/Q3 (%): {metrics['relative_error_percent']['q1']:.6f} / {metrics['relative_error_percent']['q3']:.6f}")
    print(f"Metrics saved to: {output_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
