from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from te_si_baseline.dataset10 import TESIGraphDataset10  # noqa: E402
from te_si_baseline.labels10 import (  # noqa: E402
    CHANNEL10_NAMES,
    NUM_CHANNELS_10,
    NUM_FREQ_POINTS_10,
    extract_company_10ch_label,
    validate_label10_array,
)
from te_si_baseline.splits import load_split  # noqa: E402


def to_list(x):
    return np.asarray(x, dtype=float).tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="../product_family_data")
    parser.add_argument("--split-file", type=str, default="outputs/splits/random_seed42.json")
    parser.add_argument("--split", type=str, default="train", choices=["train", "val", "test"])
    parser.add_argument("--output-dir", type=str, default="outputs/y_stats10")
    parser.add_argument("--node-feature-dim", type=int, default=47)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    split_file = Path(args.split_file)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    split_dict = load_split(split_file)
    sample_names = split_dict[args.split]

    dataset = TESIGraphDataset10(
        data_root=data_root,
        sample_names=sample_names,
        node_feature_dim=args.node_feature_dim,
        node_feature_policy="pad",
        verbose=False,
    )

    print("10-channel y statistics")
    print(f"Data root: {data_root.resolve()}")
    print(f"Split file: {split_file.resolve()}")
    print(f"Using split: {args.split}")
    print(f"Sample count: {len(dataset)}")
    print(f"Channel names: {CHANNEL10_NAMES}")
    print("Label sign: company-style negative dB = 20 * log10(abs(Sij))")

    y_list = []

    for idx, sample in enumerate(dataset.samples):
        s4p_path = Path(sample["s4p_path"])
        _, y, channel_names = extract_company_10ch_label(s4p_path)

        if list(channel_names) != list(CHANNEL10_NAMES):
            raise ValueError(f"Channel mismatch: {channel_names} != {CHANNEL10_NAMES}")

        ok, msg = validate_label10_array(y)
        if not ok:
            raise ValueError(f"Bad y for {sample['sample_name']}: {msg}")

        y_list.append(y.astype(np.float32))

        if (idx + 1) % 50 == 0:
            print(f"  processed {idx + 1}/{len(dataset)} samples")

    y_all = np.stack(y_list, axis=0)  # [N, 300, 10]

    channel_mean = y_all.mean(axis=(0, 1))  # [10]
    channel_std = y_all.std(axis=(0, 1))    # [10]
    channel_std = np.maximum(channel_std, 1e-6)

    output_mean = y_all.mean(axis=0)        # [300, 10]
    output_std = y_all.std(axis=0)          # [300, 10]
    output_std = np.maximum(output_std, 1e-6)

    global_mean = float(y_all.mean())
    global_std = float(max(y_all.std(), 1e-6))

    json_path = output_dir / f"y_stats10_{args.split}.json"
    npz_path = output_dir / f"y_stats10_{args.split}.npz"

    stats = {
        "split": args.split,
        "split_file": str(split_file),
        "data_root": str(data_root),
        "num_samples": int(y_all.shape[0]),
        "y_shape": list(y_all.shape),
        "channel_names": CHANNEL10_NAMES,
        "label_sign": "company-style negative dB = 20 * log10(abs(Sij))",
        "global_mean": global_mean,
        "global_std": global_std,
        "channel_mean": to_list(channel_mean),
        "channel_std": to_list(channel_std),
        "normalization_recommendation": "Use channel_mean/channel_std for first 10-channel normalized baseline.",
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    np.savez(
        npz_path,
        channel_names=np.array(CHANNEL10_NAMES),
        global_mean=np.array(global_mean, dtype=np.float32),
        global_std=np.array(global_std, dtype=np.float32),
        channel_mean=channel_mean.astype(np.float32),
        channel_std=channel_std.astype(np.float32),
        output_mean=output_mean.astype(np.float32),
        output_std=output_std.astype(np.float32),
    )

    print("\n10-channel y statistics completed.")
    print(f"Saved JSON: {json_path}")
    print(f"Saved NPZ:  {npz_path}")

    print("\nGlobal:")
    print(f"  mean = {global_mean:.6f}")
    print(f"  std  = {global_std:.6f}")

    print("\nPer-channel:")
    for i, name in enumerate(CHANNEL10_NAMES):
        ch = y_all[:, :, i]
        print(
            f"  {name}: "
            f"mean={channel_mean[i]:.6f}, "
            f"std={channel_std[i]:.6f}, "
            f"min={ch.min():.6f}, "
            f"max={ch.max():.6f}"
        )


if __name__ == "__main__":
    main()
