"""Check the fixed 4-channel label order and flatten/unflatten contract."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from te_si_baseline.constants import CHANNEL_NAMES, OUTPUT_DIM
from te_si_baseline.labels import extract_basic_4ch_label, flatten_label, unflatten_label


def parse_args() -> argparse.Namespace:
    """Read command line arguments."""
    parser = argparse.ArgumentParser(description="Check 4-channel label contract.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("../product_family_data"),
        help="Path to product_family_data.",
    )
    parser.add_argument("--max-files", type=int, default=3, help="Number of .s4p files to check.")
    return parser.parse_args()


def print_channel_stats(y: np.ndarray) -> None:
    """Print min, max, and mean for each fixed label channel."""
    for channel_index, channel_name in enumerate(CHANNEL_NAMES):
        values = y[:, channel_index]
        print(
            f"    {channel_name}: "
            f"min={values.min():.6g}, "
            f"max={values.max():.6g}, "
            f"mean={values.mean():.6g}"
        )


def check_one_file(s4p_path: Path) -> None:
    """Check one .s4p file against the label contract."""
    print(f"  {s4p_path}")
    _, y, channel_names = extract_basic_4ch_label(s4p_path)

    if channel_names != CHANNEL_NAMES:
        raise ValueError(f"Channel names changed: expected {CHANNEL_NAMES}, got {channel_names}")

    print(f"    CHANNEL_NAMES: {CHANNEL_NAMES}")
    print(f"    y shape: {y.shape}")
    if y.shape != (300, 4):
        raise ValueError(f"Expected y shape (300, 4), got {y.shape}")

    y_flat = flatten_label(y)
    print(f"    flattened shape: {y_flat.shape}")
    if y_flat.shape != (OUTPUT_DIM,):
        raise ValueError(f"Expected flattened shape ({OUTPUT_DIM},), got {y_flat.shape}")

    restored_y = unflatten_label(y_flat)
    if not np.allclose(restored_y, y):
        raise ValueError("unflatten_label(flatten_label(y)) is not equal to original y")

    print_channel_stats(y)
    print("    [OK] channel order contract passed")


def main() -> None:
    """Run label contract checks."""
    args = parse_args()
    data_root = args.data_root.resolve()

    print(f"Data root: {data_root}")
    if not data_root.exists():
        raise FileNotFoundError(f"data-root does not exist: {data_root}")

    s4p_paths = sorted(data_root.rglob("*.s4p"))[: args.max_files]
    if not s4p_paths:
        raise FileNotFoundError(f"No .s4p files found under {data_root}")

    for s4p_path in s4p_paths:
        check_one_file(s4p_path)

    print("Label contract check completed.")


if __name__ == "__main__":
    main()

