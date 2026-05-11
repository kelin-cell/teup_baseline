from __future__ import annotations

import argparse
import sys
from pathlib import Path

from torch_geometric.loader import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from te_si_baseline.dataset10 import TESIGraphDataset10  # noqa: E402
from te_si_baseline.labels10 import CHANNEL10_NAMES, OUTPUT_DIM_10  # noqa: E402
from te_si_baseline.splits import load_split  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="../product_family_data")
    parser.add_argument("--max-samples", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--node-feature-dim", type=int, default=47)
    parser.add_argument("--split-file", type=str, default=None)
    parser.add_argument("--split", type=str, default="train", choices=["train", "val", "test"])
    args = parser.parse_args()

    sample_names = None

    if args.split_file is not None:
        split_dict = load_split(args.split_file)
        sample_names = split_dict[args.split]
        if args.max_samples is not None:
            sample_names = sample_names[: args.max_samples]

        max_samples = None
        print(f"Using split file: {Path(args.split_file).resolve()}")
        print(f"Using split: {args.split}")
        print(f"Selected sample count: {len(sample_names)}")
    else:
        max_samples = args.max_samples

    dataset = TESIGraphDataset10(
        data_root=args.data_root,
        max_samples=max_samples,
        sample_names=sample_names,
        node_feature_dim=args.node_feature_dim,
        node_feature_policy="pad",
        verbose=True,
    )

    print("\nDataset summary:")
    for k, v in dataset.get_summary().items():
        print(f"  {k}: {v}")

    if len(dataset) == 0:
        raise ValueError("Dataset is empty.")

    first = dataset[0]

    print("\nFirst sample:")
    print(f"  sample_name: {first.sample_name}")
    print(f"  x shape: {tuple(first.x.shape)}")
    print(f"  edge_index shape: {tuple(first.edge_index.shape)}")
    if getattr(first, 'edge_attr', None) is not None:
        print(f"  edge_attr shape: {tuple(first.edge_attr.shape)}")
    print(f"  y shape: {tuple(first.y.shape)}")
    print(f"  y_curve shape: {tuple(first.y_curve.shape)}")
    print(f"  y min/max/mean: {first.y.min().item():.6f} / {first.y.max().item():.6f} / {first.y.mean().item():.6f}")

    if tuple(first.y.shape) != (1, OUTPUT_DIM_10):
        raise ValueError(f"Expected first.y shape (1, {OUTPUT_DIM_10}), got {tuple(first.y.shape)}")

    if tuple(first.y_curve.shape) != (1, 300, 10):
        raise ValueError(f"Expected first.y_curve shape (1, 300, 10), got {tuple(first.y_curve.shape)}")

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    batch = next(iter(loader))

    print("\nFirst batch:")
    print(f"  batch.num_graphs: {batch.num_graphs}")
    print(f"  batch.x shape: {tuple(batch.x.shape)}")
    print(f"  batch.edge_index shape: {tuple(batch.edge_index.shape)}")
    if getattr(batch, 'edge_attr', None) is not None:
        print(f"  batch.edge_attr shape: {tuple(batch.edge_attr.shape)}")
    print(f"  batch.batch shape: {tuple(batch.batch.shape)}")
    print(f"  batch.y shape: {tuple(batch.y.shape)}")
    print(f"  batch.y_curve shape: {tuple(batch.y_curve.shape)}")

    if batch.y.shape[-1] != OUTPUT_DIM_10:
        raise ValueError(f"Expected batch.y last dim {OUTPUT_DIM_10}, got {tuple(batch.y.shape)}")

    print("\nChannel order:")
    for i, name in enumerate(CHANNEL10_NAMES):
        print(f"  {i}: {name}")

    print("\n[OK] Dataset10 loader check completed.")


if __name__ == "__main__":
    main()
