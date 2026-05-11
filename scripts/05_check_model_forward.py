"""检查最小 GraphSAGE 模型是否能对一个 PyG batch 完成前向传播。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


# 直接运行 scripts/*.py 时，把 src/ 加入 Python 导入路径。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def parse_args() -> argparse.Namespace:
    """读取命令行参数。"""
    parser = argparse.ArgumentParser(description="Check MinimalGraphRegressor forward pass.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("../product_family_data"),
        help="Path to product_family_data.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=4,
        help="Maximum number of valid samples to load.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Batch size used by PyG DataLoader.",
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=64,
        help="Hidden dimension used by GraphSAGE layers.",
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=3,
        help="Number of GraphSAGE layers.",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.1,
        help="Dropout probability.",
    )
    return parser.parse_args()


def shape_text(value) -> str:
    """把 tensor shape 转成适合打印的字符串。"""
    shape = getattr(value, "shape", None)
    if shape is None:
        return "shape unavailable"
    return str(tuple(shape))


def print_tensor_stats(name: str, tensor) -> None:
    """打印 tensor 的 min、max、mean，不打印完整内容。"""
    print(
        f"{name}: "
        f"min={tensor.min().item():.6g}, "
        f"max={tensor.max().item():.6g}, "
        f"mean={tensor.mean().item():.6g}"
    )


def main() -> None:
    """执行模型前向传播检查。"""
    args = parse_args()

    try:
        import torch
        import torch.nn.functional as F
        from torch_geometric.loader import DataLoader
    except ImportError as exc:
        print("[MISSING] torch and torch_geometric are required for model forward check.")
        print("          Suggested commands:")
        print("          pip install -r requirements-torch-cpu.txt")
        print("          pip install torch_geometric")
        print(f"          {exc}")
        print("Model forward check completed.")
        return

    try:
        from te_si_baseline.dataset import TESIGraphDataset
        from te_si_baseline.model import MinimalGraphRegressor, count_parameters
    except ImportError as exc:
        print("[MISSING] Failed to import local dataset/model modules or their dependencies.")
        print("          Please check torch, torch_geometric, scikit-rf, and local src path.")
        print(f"          {exc}")
        print("Model forward check completed.")
        return

    dataset = TESIGraphDataset(
        data_root=args.data_root,
        max_samples=args.max_samples,
        verbose=True,
    )

    if len(dataset) == 0:
        print("[ERROR] Dataset has no valid samples.")
        print("Model forward check completed.")
        return

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    batch = next(iter(loader))

    # 根据实际数据自动读取节点特征维度，避免写死 45 后和数据不一致。
    node_in_dim = batch.x.shape[1]
    output_dim = batch.y.shape[1]

    model = MinimalGraphRegressor(
        node_in_dim=node_in_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        output_dim=output_dim,
    )

    print("Model config:")
    print(f"  node_in_dim: {node_in_dim}")
    print(f"  hidden_dim: {args.hidden_dim}")
    print(f"  num_layers: {args.num_layers}")
    print(f"  output_dim: {output_dim}")
    print(f"  trainable parameter count: {count_parameters(model)}")

    # 这里只做一次前向传播，不做 optimizer、不做 backward、不保存模型。
    model.eval()
    with torch.no_grad():
        pred = model(batch)
        loss = F.mse_loss(pred, batch.y)

    print("Forward result:")
    print(f"  batch.num_graphs: {batch.num_graphs}")
    print(f"  batch.x shape: {shape_text(batch.x)}")
    print(f"  batch.y shape: {shape_text(batch.y)}")
    print(f"  pred shape: {shape_text(pred)}")

    if tuple(pred.shape) == tuple(batch.y.shape):
        print("  [OK] pred shape matches y shape")
    else:
        print(f"  [WARNING] pred shape {tuple(pred.shape)} does not match y shape {tuple(batch.y.shape)}")

    print(f"  mse_loss: {loss.item():.6g}")
    print_tensor_stats("  pred stats", pred)
    print_tensor_stats("  y stats", batch.y)

    print("Model forward check completed.")


if __name__ == "__main__":
    main()
