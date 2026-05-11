from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from te_si_baseline.dataset10 import TESIGraphDataset10  # noqa: E402
from te_si_baseline.labels10 import (  # noqa: E402
    CHANNEL10_NAMES,
    NUM_CHANNELS_10,
    NUM_FREQ_POINTS_10,
    OUTPUT_DIM_10,
)
from te_si_baseline.normalization10 import ChannelYNormalizer10  # noqa: E402
from te_si_baseline.splits import load_split  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="../product_family_data")
    parser.add_argument("--split-file", type=str, default="outputs/splits/random_seed42.json")
    parser.add_argument("--y-stats", type=str, default="outputs/y_stats10/y_stats10_train.npz")
    parser.add_argument("--split", type=str, default="train", choices=["train", "val", "test"])
    parser.add_argument("--max-samples", type=int, default=3)
    parser.add_argument("--node-feature-dim", type=int, default=47)
    args = parser.parse_args()

    split_dict = load_split(args.split_file)
    sample_names = split_dict[args.split][: args.max_samples]

    dataset = TESIGraphDataset10(
        data_root=args.data_root,
        sample_names=sample_names,
        node_feature_dim=args.node_feature_dim,
        node_feature_policy="pad",
        verbose=False,
    )

    normalizer = ChannelYNormalizer10.from_npz(args.y_stats)

    print("10-channel y normalization check")
    print(f"split: {args.split}")
    print(f"sample count: {len(dataset)}")
    print(f"CHANNEL10_NAMES: {CHANNEL10_NAMES}")
    print(f"channel_mean: {normalizer.channel_mean}")
    print(f"channel_std:  {normalizer.channel_std}")
    print("label sign: company-style negative dB")

    all_raw = []
    all_norm = []
    max_recover_error = 0.0

    for idx in range(len(dataset)):
        data = dataset[idx]

        y_flat = data.y
        y_curve = data.y_curve

        if tuple(y_flat.shape) != (1, OUTPUT_DIM_10):
            raise ValueError(f"Bad y shape: {tuple(y_flat.shape)}")

        if tuple(y_curve.shape) != (1, NUM_FREQ_POINTS_10, NUM_CHANNELS_10):
            raise ValueError(f"Bad y_curve shape: {tuple(y_curve.shape)}")

        y_norm_flat = normalizer.normalize_flat_torch(y_flat)
        y_recovered_flat = normalizer.denormalize_flat_torch(y_norm_flat)

        recover_error = torch.max(torch.abs(y_recovered_flat - y_flat)).item()
        max_recover_error = max(max_recover_error, recover_error)

        y_norm_curve = y_norm_flat.view(1, NUM_FREQ_POINTS_10, NUM_CHANNELS_10)

        all_raw.append(y_curve.numpy())
        all_norm.append(y_norm_curve.numpy())

        print(f"\nSample {idx}: {getattr(data, 'sample_name', 'unknown')}")
        print(f"  raw y min/max/mean:  {y_flat.min().item():.6f} / {y_flat.max().item():.6f} / {y_flat.mean().item():.6f}")
        print(f"  norm y min/max/mean: {y_norm_flat.min().item():.6f} / {y_norm_flat.max().item():.6f} / {y_norm_flat.mean().item():.6f}")
        print(f"  recover max error:   {recover_error:.10f}")

    all_raw = np.concatenate(all_raw, axis=0)
    all_norm = np.concatenate(all_norm, axis=0)

    raw_mean = all_raw.mean(axis=(0, 1))
    raw_std = all_raw.std(axis=(0, 1))
    norm_mean = all_norm.mean(axis=(0, 1))
    norm_std = all_norm.std(axis=(0, 1))

    print("\nPer-channel raw/norm mean/std for checked samples:")
    for c, name in enumerate(CHANNEL10_NAMES):
        print(
            f"  {name}: "
            f"raw_mean={raw_mean[c]:.6f}, raw_std={raw_std[c]:.6f}, "
            f"norm_mean={norm_mean[c]:.6f}, norm_std={norm_std[c]:.6f}"
        )

    print(f"\nMax recovery error: {max_recover_error:.10f}")

    if max_recover_error > 1e-4:
        raise ValueError("10-channel normalization inverse check failed.")

    print("[OK] 10-channel y normalization contract passed.")


if __name__ == "__main__":
    main()
