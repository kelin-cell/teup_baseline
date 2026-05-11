"""Utilities for fixed train/val/test splits."""

from __future__ import annotations

import json
import random
from pathlib import Path


def collect_valid_sample_names(data_root: str | Path) -> list[str]:
    """Collect sample folder names that contain both graph_data.pt and .s4p."""
    data_root = Path(data_root).resolve()
    if not data_root.exists():
        raise FileNotFoundError(f"data_root does not exist: {data_root}")

    sample_names = []
    for graph_pt_path in sorted(data_root.rglob("graph_data.pt")):
        sample_dir = graph_pt_path.parent
        if sorted(sample_dir.glob("*.s4p")):
            sample_names.append(sample_dir.name)

    return sorted(sample_names)


def make_random_split(
    sample_names: list[str],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict:
    """Create a fixed random train/val/test split."""
    if len(sample_names) < 3:
        raise ValueError("Need at least 3 samples to create train/val/test split.")

    ratio_sum = train_ratio + val_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(f"train/val/test ratios must sum to 1.0, got {ratio_sum}")

    unique_names = sorted(set(sample_names))
    if len(unique_names) != len(sample_names):
        raise ValueError("sample_names contains duplicate names.")

    rng = random.Random(seed)
    shuffled = unique_names.copy()
    rng.shuffle(shuffled)

    total = len(shuffled)
    train_count = max(1, int(round(total * train_ratio)))
    val_count = max(1, int(round(total * val_ratio)))

    if train_count + val_count >= total:
        val_count = 1
        train_count = total - 2

    test_count = total - train_count - val_count
    if train_count < 1 or val_count < 1 or test_count < 1:
        raise ValueError(
            f"Invalid split sizes: train={train_count}, val={val_count}, test={test_count}"
        )

    split_dict = {
        "train": sorted(shuffled[:train_count]),
        "val": sorted(shuffled[train_count : train_count + val_count]),
        "test": sorted(shuffled[train_count + val_count :]),
    }
    validate_split(split_dict)
    return split_dict


def save_split(split_dict: dict, output_path: str | Path, metadata: dict | None = None) -> None:
    """Save split dictionary as JSON with metadata."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "train": split_dict["train"],
        "val": split_dict["val"],
        "test": split_dict["test"],
        "metadata": metadata or {},
    }
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def load_split(split_path: str | Path) -> dict:
    """Load split JSON and return the split dictionary."""
    split_path = Path(split_path)
    with split_path.open("r", encoding="utf-8") as file:
        split_dict = json.load(file)
    validate_split(split_dict)
    return split_dict


def validate_split(split_dict: dict) -> dict:
    """Validate split keys, duplicates, and intersections."""
    for key in ["train", "val", "test"]:
        if key not in split_dict:
            raise ValueError(f"Split missing required key: {key}")
        if not isinstance(split_dict[key], list):
            raise ValueError(f"Split key {key!r} must be a list.")

    train = set(split_dict["train"])
    val = set(split_dict["val"])
    test = set(split_dict["test"])

    all_names = split_dict["train"] + split_dict["val"] + split_dict["test"]
    if len(all_names) != len(set(all_names)):
        raise ValueError("Split contains duplicate sample names.")

    if train & val or train & test or val & test:
        raise ValueError("Split train/val/test sets must not overlap.")

    return {
        "train_count": len(train),
        "val_count": len(val),
        "test_count": len(test),
        "total_count": len(all_names),
    }

