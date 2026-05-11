from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from te_si_baseline.labels10 import (  # noqa: E402
    CHANNEL10_NAMES,
    CHANNEL10_S_INDICES,
    FREQ_START_GHZ_10,
    FREQ_STOP_GHZ_10,
    NUM_CHANNELS_10,
    NUM_FREQ_POINTS_10,
    OUTPUT_DIM_10,
    extract_company_10ch_label,
    flatten_label10,
    unflatten_label10,
    validate_label10_array,
)


def find_s4p_files(data_root: Path):
    """Find all .s4p files under data_root."""
    return sorted(data_root.rglob("*.s4p"))


def save_plot(freq, y, sample_name, output_path):
    """Save 10-channel label plot."""
    fig, axes = plt.subplots(5, 2, figsize=(14, 14), sharex=True)
    axes = axes.reshape(-1)

    for c, name in enumerate(CHANNEL10_NAMES):
        ax = axes[c]
        ax.plot(freq, y[:, c])
        ax.set_title(name)
        ax.set_ylabel("dB")
        ax.grid(True)

    for ax in axes[-2:]:
        ax.set_xlabel("Frequency (GHz)")

    fig.suptitle(sample_name)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="../product_family_data")
    parser.add_argument("--max-files", type=int, default=3)
    parser.add_argument("--save-plots", action="store_true")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    s4p_files = find_s4p_files(data_root)

    if not s4p_files:
        raise FileNotFoundError(f"No .s4p files found under {data_root}")

    s4p_files = s4p_files[: args.max_files]

    print("Company-style 10-channel label check")
    print(f"Data root: {data_root.resolve()}")
    print(f"Frequency range: {FREQ_START_GHZ_10}-{FREQ_STOP_GHZ_10} GHz")
    print(f"Expected y shape: ({NUM_FREQ_POINTS_10}, {NUM_CHANNELS_10})")
    print(f"Expected flattened shape: ({OUTPUT_DIM_10},)")
    print("\nChannel order and S indices:")
    for name in CHANNEL10_NAMES:
        out_idx, in_idx = CHANNEL10_S_INDICES[name]
        print(f"  {name}: s[:, {out_idx}, {in_idx}]")

    print("\nIMPORTANT:")
    print("  This uses company-style negative dB: 20 * log10(abs(Sij) + eps)")
    print("  Most values should be <= 0 dB. Small positive values may happen due to numerical data.")

    for i, s4p_path in enumerate(s4p_files):
        print("=" * 80)
        print(f"[{i}] {s4p_path}")

        freq, y, channel_names = extract_company_10ch_label(s4p_path)

        ok, msg = validate_label10_array(y)
        print(f"validation: {msg}")

        if not ok:
            raise ValueError(f"Label validation failed for {s4p_path}: {msg}")

        y_flat = flatten_label10(y)
        y_back = unflatten_label10(y_flat)

        if not np.allclose(y, y_back, atol=1e-6):
            raise ValueError("flatten/unflatten check failed")

        print(f"freq shape: {freq.shape}, min={freq.min():.6g}, max={freq.max():.6g}")
        print(f"y shape: {y.shape}")
        print(f"flatten shape: {y_flat.shape}")
        print("[OK] flatten/unflatten contract passed")

        positive_ratio = float((y > 0).mean())
        print(f"positive value ratio: {positive_ratio:.6f}")

        print("Per-channel stats:")
        for c, name in enumerate(channel_names):
            ch = y[:, c]
            print(
                f"  {name}: min={ch.min():.6f}, max={ch.max():.6f}, "
                f"mean={ch.mean():.6f}"
            )

        if args.save_plots:
            sample_name = s4p_path.parent.name
            out = PROJECT_ROOT / "outputs" / "label10_check_plots" / f"{sample_name}.png"
            save_plot(freq, y, sample_name, out)
            print(f"saved plot: {out}")

    print("=" * 80)
    print("[OK] company-style 10-channel label check completed.")


if __name__ == "__main__":
    main()
