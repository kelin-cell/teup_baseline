"""Create a fixed train/val/test split JSON file."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from te_si_baseline.splits import collect_valid_sample_names, make_random_split, save_split


def parse_args() -> argparse.Namespace:
    """Read command line arguments."""
    parser = argparse.ArgumentParser(description="Create fixed train/val/test split.")
    parser.add_argument("--data-root", type=Path, default=Path("../product_family_data"))
    parser.add_argument("--output", type=Path, default=Path("outputs/splits/random_seed42.json"))
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def resolve_output_path(path: Path) -> Path:
    """Resolve relative output paths inside the project root."""
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def main() -> None:
    """Create and save split file."""
    args = parse_args()
    data_root = args.data_root.resolve()
    output_path = resolve_output_path(args.output).resolve()

    sample_names = collect_valid_sample_names(data_root)
    split_dict = make_random_split(
        sample_names,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    metadata = {
        "data_root": str(data_root),
        "seed": args.seed,
        "train_ratio": args.train_ratio,
        "val_ratio": args.val_ratio,
        "test_ratio": args.test_ratio,
        "total_samples": len(sample_names),
    }
    save_split(split_dict, output_path, metadata=metadata)

    print(f"total samples: {len(sample_names)}")
    print(f"train count: {len(split_dict['train'])}")
    print(f"val count: {len(split_dict['val'])}")
    print(f"test count: {len(split_dict['test'])}")
    print(f"output path: {output_path}")


if __name__ == "__main__":
    main()

