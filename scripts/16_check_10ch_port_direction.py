from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import skrf as rf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from te_si_baseline.labels10 import complex_to_company_db  # noqa: E402


PAIR_CANDIDATES = {
    "IL13": ((2, 0), (0, 2)),      # S31 vs S13
    "IL24": ((3, 1), (1, 3)),      # S42 vs S24
    "FEXT14": ((3, 0), (0, 3)),    # S41 vs S14
    "FEXT23": ((2, 1), (1, 2)),    # S32 vs S23
    "NEXT12": ((1, 0), (0, 1)),    # S21 vs S12
    "NEXT34": ((3, 2), (2, 3)),    # S43 vs S34
}


def find_s4p_files(data_root: Path):
    return sorted(data_root.rglob("*.s4p"))


def read_s4p(path: Path):
    ntwk = rf.Network(str(path))
    return ntwk.f / 1e9, ntwk.s


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="../product_family_data")
    parser.add_argument("--max-files", type=int, default=20)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    s4p_files = find_s4p_files(data_root)[: args.max_files]

    if not s4p_files:
        raise FileNotFoundError(f"No .s4p files found under {data_root}")

    print("10-channel port direction / reciprocity check")
    print(f"Data root: {data_root.resolve()}")
    print(f"Files checked: {len(s4p_files)}")
    print()
    print("Each pair compares two possible directions, e.g. S31 vs S13.")
    print("If MAE is near 0, direction does not matter for this dataset.")
    print("If MAE is large, we must choose direction carefully.")
    print("=" * 80)

    all_stats = {name: [] for name in PAIR_CANDIDATES}

    for path in s4p_files:
        _, s = read_s4p(path)

        if s.shape[1:] != (4, 4):
            raise ValueError(f"Bad s shape for {path}: {s.shape}")

        for name, (idx_a, idx_b) in PAIR_CANDIDATES.items():
            a = complex_to_company_db(s[:, idx_a[0], idx_a[1]])
            b = complex_to_company_db(s[:, idx_b[0], idx_b[1]])

            diff = np.abs(a - b)
            all_stats[name].append(
                {
                    "sample": path.parent.name,
                    "mae": float(diff.mean()),
                    "max": float(diff.max()),
                    "idx_a": idx_a,
                    "idx_b": idx_b,
                }
            )

    for name, rows in all_stats.items():
        maes = np.array([r["mae"] for r in rows])
        maxs = np.array([r["max"] for r in rows])

        idx_a = rows[0]["idx_a"]
        idx_b = rows[0]["idx_b"]

        print(f"{name}: s[:, {idx_a[0]}, {idx_a[1]}] vs s[:, {idx_b[0]}, {idx_b[1]}]")
        print(f"  mean MAE over samples: {maes.mean():.6f} dB")
        print(f"  max  MAE over samples: {maes.max():.6f} dB")
        print(f"  mean max-diff over samples: {maxs.mean():.6f} dB")
        print(f"  max  max-diff over samples: {maxs.max():.6f} dB")

        worst_idx = int(np.argmax(maes))
        worst = rows[worst_idx]
        print(f"  worst sample: {worst['sample']}, MAE={worst['mae']:.6f}, max={worst['max']:.6f}")
        print()

    print("[OK] port direction check completed.")


if __name__ == "__main__":
    main()
