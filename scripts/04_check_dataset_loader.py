"""检查 TESIGraphDataset 和 PyG DataLoader 是否能正常读取并 batch。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


# 直接运行 scripts/*.py 时，手动把 src/ 加到 Python 导入路径。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def parse_args() -> argparse.Namespace:
    """读取命令行参数。"""
    parser = argparse.ArgumentParser(description="Check the minimal TE SI dataset loader.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("../product_family_data"),
        help="Path to product_family_data.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=5,
        help="Maximum number of valid samples to load.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Batch size used by PyG DataLoader.",
    )
    parser.add_argument(
        "--node-feature-dim",
        type=int,
        default=None,
        help="Pad node features to this dimension, for example 46.",
    )
    return parser.parse_args()


def shape_text(value) -> str:
    """把 tensor 的 shape 转成简单字符串。"""
    shape = getattr(value, "shape", None)
    if shape is None:
        return "shape unavailable"
    return str(tuple(shape))


def print_dataset_summary(dataset) -> None:
    """打印数据集摘要。"""
    summary = dataset.get_summary()
    print("Dataset summary:")
    print(f"  num_samples: {summary['num_samples']}")
    print(f"  skipped_missing_s4p: {summary['skipped_missing_s4p']}")
    print(f"  first_sample_name: {summary['first_sample_name']}")
    print(f"  last_sample_name: {summary['last_sample_name']}")
    print(f"  node_feature_dim: {summary.get('node_feature_dim')}")
    print(f"  node_feature_policy: {summary.get('node_feature_policy')}")


def print_single_sample(data) -> None:
    """打印 dataset[0] 的关键字段 shape 和标签统计。"""
    print("First sample:")
    print(f"  sample_name: {getattr(data, 'sample_name', None)}")
    print(f"  x shape: {shape_text(data.x)}")
    print(f"  edge_index shape: {shape_text(data.edge_index)}")
    print(f"  edge_attr shape: {shape_text(getattr(data, 'edge_attr', None))}")
    print(f"  y shape: {shape_text(data.y)}")
    print(f"  y_curve shape: {shape_text(data.y_curve)}")
    print(
        f"  y stats: min={data.y.min().item():.6g}, "
        f"max={data.y.max().item():.6g}, "
        f"mean={data.y.mean().item():.6g}"
    )


def print_batch(batch, expected_batch_size: int, output_dim: int, num_freq_points: int, num_channels: int) -> None:
    """打印第一个 batch 的关键字段 shape，并检查 y/y_curve 是否符合预期。"""
    print("First batch:")
    print(f"  batch.x shape: {shape_text(batch.x)}")
    print(f"  batch.edge_index shape: {shape_text(batch.edge_index)}")
    print(f"  batch.edge_attr shape: {shape_text(getattr(batch, 'edge_attr', None))}")
    print(f"  batch.batch shape: {shape_text(batch.batch)}")
    print(f"  batch.y shape: {shape_text(batch.y)}")
    print(f"  batch.y_curve shape: {shape_text(batch.y_curve)}")
    print(f"  batch.num_graphs: {batch.num_graphs}")

    expected_y_shape = (expected_batch_size, output_dim)
    expected_y_curve_shape = (expected_batch_size, num_freq_points, num_channels)

    if tuple(batch.y.shape) != expected_y_shape:
        print(f"  [WARNING] Expected batch.y shape {expected_y_shape}, got {tuple(batch.y.shape)}")

    if tuple(batch.y_curve.shape) != expected_y_curve_shape:
        print(
            f"  [WARNING] Expected batch.y_curve shape {expected_y_curve_shape}, "
            f"got {tuple(batch.y_curve.shape)}"
        )


def main() -> None:
    """执行 dataset loader 检查流程。"""
    args = parse_args()

    try:
        from torch_geometric.loader import DataLoader
    except ImportError as exc:
        print("[MISSING] torch_geometric is required for PyG DataLoader.")
        print("          Suggested command: pip install torch_geometric")
        print(f"          {exc}")
        print("Dataset loader check completed.")
        return

    try:
        from te_si_baseline.dataset import TESIGraphDataset
        from te_si_baseline.constants import NUM_CHANNELS, NUM_FREQ_POINTS, OUTPUT_DIM
    except ImportError as exc:
        print("[MISSING] Failed to import TESIGraphDataset dependencies.")
        print("          Please check torch, numpy, scikit-rf, and local src path.")
        print(f"          {exc}")
        print("Dataset loader check completed.")
        return

    dataset = TESIGraphDataset(
        data_root=args.data_root,
        max_samples=args.max_samples,
        verbose=True,
        node_feature_dim=args.node_feature_dim,
        node_feature_policy="pad",
    )

    print_dataset_summary(dataset)

    if len(dataset) == 0:
        print("[ERROR] Dataset has no valid samples.")
        print("Dataset loader check completed.")
        return

    first_sample = dataset[0]
    print_single_sample(first_sample)

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    batch = next(iter(loader))

    # 最后一个 batch 可能小于 batch_size；第一个 batch 通常等于 min(batch_size, len(dataset))。
    expected_batch_size = min(args.batch_size, len(dataset))
    print_batch(batch, expected_batch_size, OUTPUT_DIM, NUM_FREQ_POINTS, NUM_CHANNELS)

    print("Dataset loader check completed.")


if __name__ == "__main__":
    main()
