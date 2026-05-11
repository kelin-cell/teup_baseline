"""深入查看 graph_data.pt 的内部结构；这个脚本不训练模型。"""

from __future__ import annotations

# argparse 用来读取命令行参数。
import argparse

# pathlib.Path 用来处理路径，兼容 Windows。
from pathlib import Path
from typing import Any

# numpy / pandas 用来识别和摘要 array、DataFrame。
import numpy as np
import pandas as pd


# 这里先不在文件顶部 import torch。
# 原因：torch 导入可能比较慢；延迟到 main() 里导入，--help 会更快。
TORCH = None


# 这些 key 是我们关心的图数据相关字段。
# 后面会在 dict 里递归搜索它们。
IMPORTANT_KEYS = {
    "x",
    "edge_index",
    "edge_attr",
    "y",
    "data",
    "graph",
    "node_features",
    "edge_features",
    "node_scaler",
    "edge_scaler",
    "metadata",
    "config",
    "scaler",
    "scalers",
}


def parse_args() -> argparse.Namespace:
    """读取命令行参数。"""
    parser = argparse.ArgumentParser(description="Inspect graph_data.pt internal structure.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("../product_family_data"),
        help="Path to product_family_data.",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=3,
        help="Maximum number of graph_data.pt files to inspect.",
    )
    parser.add_argument(
        "--sample-name",
        type=str,
        default=None,
        help="Only inspect graph_data.pt files whose path contains this text.",
    )
    return parser.parse_args()


def indent_text(indent: int) -> str:
    """生成缩进空格，让递归打印的层级更清楚。"""
    return " " * indent


def numeric_summary(array: np.ndarray) -> str:
    """给 numpy 数组生成简短统计，不打印完整数组。"""
    if array.size == 0:
        return "empty"

    if not np.issubdtype(array.dtype, np.number):
        return "non-numeric"

    # 只统计有限数值，避免 nan / inf 影响 min、max、mean。
    finite_values = array[np.isfinite(array)]
    if finite_values.size == 0:
        return "no finite numeric values"

    return (
        f"min={finite_values.min():.6g}, "
        f"max={finite_values.max():.6g}, "
        f"mean={finite_values.mean():.6g}"
    )


def summarize_tensor(tensor: Any) -> str:
    """给 torch.Tensor 生成简短统计，不打印完整 tensor。"""
    torch = TORCH
    if torch is None:
        return f"{type(tensor)} shape={getattr(tensor, 'shape', 'shape unavailable')}"

    shape = tuple(tensor.shape)
    dtype = tensor.dtype

    if tensor.numel() == 0:
        return f"torch.Tensor shape={shape}, dtype={dtype}, empty"

    # 为了计算 min/max/mean，把 tensor 转成 CPU 上的 float64。
    # 如果是复数 tensor，就统计绝对值。
    if not tensor.is_floating_point() and not tensor.is_complex():
        values = tensor.detach().cpu().to(torch.float64)
    elif tensor.is_complex():
        values = tensor.detach().cpu().abs().to(torch.float64)
    else:
        values = tensor.detach().cpu().to(torch.float64)

    finite_values = values[torch.isfinite(values)]
    if finite_values.numel() == 0:
        stats = "no finite numeric values"
    else:
        stats = (
            f"min={finite_values.min().item():.6g}, "
            f"max={finite_values.max().item():.6g}, "
            f"mean={finite_values.mean().item():.6g}"
        )

    return f"torch.Tensor shape={shape}, dtype={dtype}, {stats}"


def is_sklearn_like(obj: Any) -> bool:
    """判断一个对象是否像 scikit-learn 里的 scaler 等工具对象。"""
    module_name = type(obj).__module__
    return module_name.startswith("sklearn")


def summarize_object(obj: Any, indent: int = 0, max_depth: int = 3) -> None:
    """递归打印对象摘要；只看结构，不打印巨大内容。"""
    prefix = indent_text(indent)

    # 递归太深会刷屏，所以超过 max_depth 就停止。
    if indent // 2 >= max_depth:
        print(f"{prefix}... max depth reached")
        return

    torch = TORCH
    if torch is not None and isinstance(obj, torch.Tensor):
        print(f"{prefix}{summarize_tensor(obj)}")
        return

    if isinstance(obj, np.ndarray):
        print(
            f"{prefix}numpy.ndarray shape={obj.shape}, "
            f"dtype={obj.dtype}, {numeric_summary(obj)}"
        )
        return

    if isinstance(obj, pd.DataFrame):
        print(f"{prefix}pandas.DataFrame shape={obj.shape}")
        print(f"{prefix}columns={list(obj.columns)}")
        print(f"{prefix}head(3):")
        print(obj.head(3).to_string(index=False))
        return

    if isinstance(obj, dict):
        print(f"{prefix}dict with {len(obj)} keys")
        for key, value in obj.items():
            print(f"{prefix}  key={key!r}:")
            summarize_object(value, indent + 4, max_depth)
        return

    if isinstance(obj, (list, tuple)):
        print(f"{prefix}{type(obj).__name__} length={len(obj)}")
        # list / tuple 可能很长，所以只摘要前 3 个元素。
        for index, value in enumerate(obj[:3]):
            print(f"{prefix}  [{index}]:")
            summarize_object(value, indent + 4, max_depth)
        if len(obj) > 3:
            print(f"{prefix}  ... {len(obj) - 3} more items")
        return

    # 有些对象不是 tensor / array，但也有 shape 属性。
    shape = getattr(obj, "shape", None)
    if shape is not None:
        print(f"{prefix}{type(obj)} shape={shape}")
        return

    # scaler 等对象只打印类型，不继续展开，避免输出过多内部细节。
    if is_sklearn_like(obj):
        print(f"{prefix}{type(obj)}")
        return

    print(f"{prefix}{type(obj)}")


def find_important_keys(obj: Any, path: str = "root", max_depth: int = 4) -> list[str]:
    """在嵌套 dict/list 里寻找重要图数据字段。"""
    if max_depth < 0:
        return []

    matches: list[str] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            key_text = str(key)
            child_path = f"{path}.{key_text}"
            if key_text in IMPORTANT_KEYS:
                matches.append(child_path)
            matches.extend(find_important_keys(value, child_path, max_depth - 1))
    elif isinstance(obj, (list, tuple)):
        # list 也可能嵌套 dict；同样只看前 3 个，避免输出太多。
        for index, value in enumerate(obj[:3]):
            matches.extend(find_important_keys(value, f"{path}[{index}]", max_depth - 1))

    return matches


def print_pyg_shapes(obj: Any, prefix: str = "  ") -> bool:
    """如果对象像 PyTorch Geometric 的 Data 对象，就打印常见字段 shape。"""
    has_graph_field = any(hasattr(obj, name) for name in ["x", "edge_index", "edge_attr", "y"])
    is_pyg_module = type(obj).__module__.startswith("torch_geometric")
    if not has_graph_field and not is_pyg_module:
        return False

    print(f"{prefix}Possible PyG Data object: {type(obj)}")
    for name in ["x", "edge_index", "edge_attr", "y"]:
        if hasattr(obj, name):
            value = getattr(obj, name)
            print(f"{prefix}  {name} shape: {getattr(value, 'shape', 'shape unavailable')}")
        elif name == "y":
            print(f"{prefix}  y shape: not found")
    return True


def inspect_possible_graph_objects(obj: Any) -> None:
    """检查顶层对象和常见嵌套字段是否像 PyG Data 对象。"""
    if print_pyg_shapes(obj):
        return

    if isinstance(obj, dict):
        for key in ["data", "graph"]:
            if key in obj:
                print(f"  Checking nested {key!r} for PyG-like fields:")
                print_pyg_shapes(obj[key], prefix="    ")


def select_graph_paths(data_root: Path, max_files: int, sample_name: str | None) -> list[Path]:
    """找到 graph_data.pt 文件，并按参数选择要检查的文件。"""
    graph_paths = sorted(data_root.rglob("graph_data.pt"))

    # 如果指定 sample_name，只保留路径字符串里包含这个名字的文件。
    if sample_name:
        graph_paths = [path for path in graph_paths if sample_name in str(path)]

    return graph_paths[:max_files]


def inspect_graph_file(graph_path: Path) -> None:
    """加载并检查一个 graph_data.pt 文件。"""
    torch = TORCH
    if torch is None:
        print("[MISSING] torch is required to read graph_data.pt files.")
        print("          Suggested command: pip install -r requirements-torch-cpu.txt")
        return

    print("=" * 80)
    print(f"File: {graph_path}")

    try:
        # graph_data.pt 是 PyTorch 保存的文件，所以用 torch.load 读取。
        obj = torch.load(graph_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        print(f"[ERROR] Failed to load graph_data.pt: {exc}")
        return

    print(f"Top-level object type: {type(obj)}")

    # 如果顶层是 dict，先打印所有 key，这是理解数据结构的第一步。
    if isinstance(obj, dict):
        print(f"Top-level keys: {list(obj.keys())}")
    else:
        common_fields = [
            name
            for name in ["x", "edge_index", "edge_attr", "y", "num_nodes", "num_edges"]
            if hasattr(obj, name)
        ]
        print(f"Common fields found by dir/hasattr: {common_fields}")

    # 查找 x、edge_index、node_features 等重要字段可能藏在哪里。
    important_matches = find_important_keys(obj)
    if important_matches:
        print("Important keys found:")
        for match in important_matches:
            print(f"  {match}")
    else:
        print("Important keys found: none")

    # 额外检查是否存在 PyG Data 风格的对象。
    inspect_possible_graph_objects(obj)

    # 最后打印完整的结构摘要。
    print("Object summary:")
    summarize_object(obj, indent=2, max_depth=3)


def main() -> None:
    """执行 graph_data.pt 结构检查流程。"""
    global TORCH

    args = parse_args()
    data_root = args.data_root.resolve()

    try:
        # 在这里导入 torch，并保存到全局变量 TORCH，供其他函数使用。
        import torch
    except ImportError as exc:
        print("[MISSING] torch is required to read graph_data.pt files.")
        print("          Suggested command: pip install -r requirements-torch-cpu.txt")
        print(f"          {exc}")
        return

    TORCH = torch

    print(f"Data root: {data_root}")
    if not data_root.exists():
        print(f"[MISSING] data-root does not exist: {data_root}")
        return

    if not data_root.is_dir():
        print(f"[ERROR] data-root is not a directory: {data_root}")
        return

    graph_paths = select_graph_paths(data_root, args.max_files, args.sample_name)
    if not graph_paths:
        print("No graph_data.pt files found for the given filters.")
        return

    for graph_path in graph_paths:
        try:
            inspect_graph_file(graph_path)
        except Exception as exc:
            # 单个文件出错时，继续检查下一个文件。
            print(f"[ERROR] Unexpected error while inspecting {graph_path}: {exc}")

    print("=" * 80)
    print("Graph inspection completed.")


if __name__ == "__main__":
    main()

