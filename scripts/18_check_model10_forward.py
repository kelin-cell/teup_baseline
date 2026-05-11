from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from te_si_baseline.dataset10 import TESIGraphDataset10  # noqa: E402
from te_si_baseline.labels10 import CHANNEL10_NAMES, OUTPUT_DIM_10  # noqa: E402
from te_si_baseline.model import MinimalGraphRegressor, count_parameters  # noqa: E402
from te_si_baseline.splits import load_split  # noqa: E402


def choose_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="../product_family_data")
    parser.add_argument("--max-samples", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--node-feature-dim", type=int, default=47)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--split-file", type=str, default=None)
    parser.add_argument("--split", type=str, default="train", choices=["train", "val", "test"])
    args = parser.parse_args()

    device = choose_device(args.device)

    sample_names = None
    max_samples = args.max_samples

    if args.split_file is not None:
        split_dict = load_split(args.split_file)
        sample_names = split_dict[args.split]
        if args.max_samples is not None:
            sample_names = sample_names[: args.max_samples]
        max_samples = None
        print(f"Using split file: {Path(args.split_file).resolve()}")
        print(f"Using split: {args.split}")
        print(f"Selected sample count: {len(sample_names)}")

    dataset = TESIGraphDataset10(
        data_root=args.data_root,
        max_samples=max_samples,
        sample_names=sample_names,
        node_feature_dim=args.node_feature_dim,
        node_feature_policy="pad",
        verbose=True,
    )

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    batch = next(iter(loader)).to(device)

    model = MinimalGraphRegressor(
        node_in_dim=args.node_feature_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        output_dim=OUTPUT_DIM_10,
    ).to(device)

    model.eval()

    with torch.no_grad():
        pred = model(batch)
        loss = F.mse_loss(pred, batch.y)

    print("\n10-channel model forward check")
    print(f"Device: {device}")
    print("Model config:")
    print(f"  node_feature_dim: {args.node_feature_dim}")
    print(f"  hidden_dim: {args.hidden_dim}")
    print(f"  num_layers: {args.num_layers}")
    print(f"  dropout: {args.dropout}")
    print(f"  output_dim: {OUTPUT_DIM_10}")
    print(f"  trainable parameter count: {count_parameters(model)}")

    print("\nBatch:")
    print(f"  batch.num_graphs: {batch.num_graphs}")
    print(f"  batch.x shape: {tuple(batch.x.shape)}")
    print(f"  batch.y shape: {tuple(batch.y.shape)}")
    print(f"  batch.y_curve shape: {tuple(batch.y_curve.shape)}")

    print("\nForward result:")
    print(f"  pred shape: {tuple(pred.shape)}")
    print(f"  mse_loss: {loss.item():.6f}")
    print(f"  pred min/max/mean: {pred.min().item():.6f} / {pred.max().item():.6f} / {pred.mean().item():.6f}")
    print(f"  y min/max/mean: {batch.y.min().item():.6f} / {batch.y.max().item():.6f} / {batch.y.mean().item():.6f}")

    if pred.shape != batch.y.shape:
        raise ValueError(f"pred shape {tuple(pred.shape)} != y shape {tuple(batch.y.shape)}")

    if pred.shape[-1] != OUTPUT_DIM_10:
        raise ValueError(f"pred last dim should be {OUTPUT_DIM_10}, got {tuple(pred.shape)}")

    print("\nChannel order:")
    for i, name in enumerate(CHANNEL10_NAMES):
        print(f"  {i}: {name}")

    print("\n[OK] 10-channel model forward check completed.")


if __name__ == "__main__":
    main()
