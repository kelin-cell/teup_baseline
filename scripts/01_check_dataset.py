"""检查 TE AI Cup 数据集结构；这个脚本只检查数据，不训练模型。"""

from __future__ import annotations

# argparse 用来读取命令行参数，比如 --data-root。
import argparse

# pathlib.Path 是现代 Python 推荐的路径写法，兼容 Windows。
from pathlib import Path
from typing import Iterable

# pandas 主要用来读取 index.csv。
import pandas as pd


def parse_args() -> argparse.Namespace:
    """读取命令行参数。"""
    parser = argparse.ArgumentParser(description="Check dataset files for the TE SI baseline.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("../product_family_data"),
        help="Path to product_family_data.",
    )
    return parser.parse_args()


def print_index_csv(index_path: Path) -> None:
    """读取 index.csv，并打印行数、列名和前 5 行。"""
    if not index_path.exists():
        print(f"[MISSING] index.csv not found: {index_path}")
        return

    try:
        # read_csv 会把 csv 文件读成 DataFrame，也就是表格。
        index_df = pd.read_csv(index_path)
    except Exception as exc:
        # 读取失败时只打印错误，不让整个脚本崩溃。
        print(f"[ERROR] Failed to read index.csv: {index_path}")
        print(f"        {exc}")
        return

    print("[OK] index.csv found")
    print(f"Rows: {len(index_df)}")
    print(f"Columns: {list(index_df.columns)}")
    print("First 5 rows:")
    print(index_df.head(5))


def count_files(data_root: Path) -> dict[str, int]:
    """递归统计数据目录里几类关键文件的数量。"""
    # iterdir() 只看第一层；这里用来统计 data_root 下面有多少直接子文件夹。
    child_dirs = [path for path in data_root.iterdir() if path.is_dir()]

    # rglob("*") 会递归扫描 data_root 下所有文件和文件夹。
    all_files = [path for path in data_root.rglob("*") if path.is_file()]

    return {
        "subfolders": len(child_dirs),
        "graph_data.pt": sum(1 for path in all_files if path.name == "graph_data.pt"),
        "*_nodes.csv": sum(1 for path in all_files if path.name.endswith("_nodes.csv")),
        "*_rels.csv": sum(1 for path in all_files if path.name.endswith("_rels.csv")),
        "*.s4p": sum(1 for path in all_files if path.suffix.lower() == ".s4p"),
        "*.aedt": sum(1 for path in all_files if path.suffix.lower() == ".aedt"),
        "*.step": sum(1 for path in all_files if path.suffix.lower() == ".step"),
    }


def print_file_counts(counts: dict[str, int]) -> None:
    """把文件数量统计结果打印出来。"""
    print("File counts:")
    for name, count in counts.items():
        print(f"  {name}: {count}")


def shape_text(value) -> str:
    """把 tensor、array 等对象的 shape 转成容易阅读的字符串。"""
    shape = getattr(value, "shape", None)
    if shape is None:
        return "shape unavailable"
    return str(tuple(shape))


def print_graph_attribute(graph, attribute_name: str) -> None:
    """如果图对象有某个属性，就打印这个属性的 shape。"""
    if hasattr(graph, attribute_name):
        value = getattr(graph, attribute_name)
        print(f"    {attribute_name}: {shape_text(value)}")
    elif attribute_name == "y":
        # y 通常表示模型训练标签。没有 y 时，标签可能需要从 .s4p 文件里提取。
        print("    No y found in graph_data.pt, labels may need to be loaded from .s4p")
    else:
        print(f"    No {attribute_name} found")


def print_dict_graph_summary(graph_dict: dict) -> None:
    """当 graph_data.pt 读出来是 dict 时，打印 key 和常见字段 shape。"""
    print(f"    dict keys: {list(graph_dict.keys())}")

    # 有些数据不是 x / edge_attr 命名，而是 node_features / edge_features。
    for key in ["node_features", "edge_index", "edge_features", "edge_attr", "y"]:
        if key in graph_dict:
            print(f"    {key}: {shape_text(graph_dict[key])}")

    # 有些 dict 会把真正的图数据放在 data 或 graph 这个嵌套字段里。
    for nested_key in ["data", "graph"]:
        if nested_key not in graph_dict:
            continue

        nested_graph = graph_dict[nested_key]
        print(f"    nested {nested_key!r} type: {type(nested_graph)}")

        if isinstance(nested_graph, dict):
            print(f"    nested {nested_key!r} keys: {list(nested_graph.keys())}")
            for key in ["x", "edge_index", "edge_attr", "y", "node_features", "edge_features"]:
                if key in nested_graph:
                    print(f"    nested {nested_key!r}.{key}: {shape_text(nested_graph[key])}")
        else:
            # 如果嵌套对象不是 dict，尝试按 PyG Data 风格读取属性。
            for attribute_name in ["x", "edge_index", "edge_attr", "y"]:
                print_graph_attribute(nested_graph, attribute_name)


def check_graph_files(graph_paths: Iterable[Path]) -> None:
    """加载少量 graph_data.pt，检查里面大概有什么字段。"""
    try:
        # torch 只在需要读取 .pt 文件时导入。
        import torch
    except ImportError as exc:
        print("[MISSING] torch is required to read graph_data.pt files.")
        print("          Suggested command: pip install -r requirements-torch-cpu.txt")
        print(f"          {exc}")
        return

    print("Checking graph_data.pt files:")
    for graph_path in graph_paths:
        print(f"  {graph_path}")
        try:
            # map_location="cpu" 表示即使文件原来在 GPU 保存，也强制读到 CPU。
            # weights_only=False 是为了兼容包含普通 Python 对象的 .pt 文件。
            graph = torch.load(graph_path, map_location="cpu", weights_only=False)
        except Exception as exc:
            print(f"    [ERROR] Failed to load graph_data.pt: {exc}")
            continue

        print(f"    object type: {type(graph)}")
        if isinstance(graph, dict):
            print_dict_graph_summary(graph)
        else:
            for attribute_name in ["x", "edge_index", "edge_attr", "y"]:
                print_graph_attribute(graph, attribute_name)


def check_s4p_files(s4p_paths: Iterable[Path]) -> None:
    """用 scikit-rf 读取少量 .s4p 文件，检查频率范围和 S 参数矩阵形状。"""
    try:
        import skrf as rf
    except ImportError as exc:
        print("[MISSING] scikit-rf is required to read .s4p files.")
        print("          Suggested command: pip install -r requirements.txt")
        print(f"          {exc}")
        return

    print("Checking .s4p files:")
    for s4p_path in s4p_paths:
        print(f"  {s4p_path}")
        try:
            # rf.Network 可以读取 Touchstone 文件，比如 .s4p。
            network = rf.Network(str(s4p_path))
        except Exception as exc:
            print(f"    [ERROR] Failed to read .s4p: {exc}")
            continue

        # network.f 的单位是 Hz；除以 1e9 后变成 GHz。
        frequency_ghz = network.f / 1e9
        print(f"    frequency points: {len(frequency_ghz)}")
        print(f"    frequency min GHz: {frequency_ghz.min():.6g}")
        print(f"    frequency max GHz: {frequency_ghz.max():.6g}")
        print(f"    s matrix shape: {network.s.shape}")


def main() -> None:
    """执行完整的数据集检查流程。"""
    args = parse_args()

    # resolve() 会把相对路径变成绝对路径，打印时更清楚。
    data_root = args.data_root.resolve()

    print(f"Data root: {data_root}")
    if not data_root.exists():
        print(f"[MISSING] data-root does not exist: {data_root}")
        print()
        print("Dataset check completed.")
        return

    if not data_root.is_dir():
        print(f"[ERROR] data-root is not a directory: {data_root}")
        print()
        print("Dataset check completed.")
        return

    print("[OK] data-root exists")
    print()

    # 第一步：检查 index.csv。
    print_index_csv(data_root / "index.csv")
    print()

    # 第二步：统计各种文件数量。
    counts = count_files(data_root)
    print_file_counts(counts)
    print()

    # 第三步：只读取前 3 个 graph_data.pt 做快速检查。
    graph_paths = sorted(data_root.rglob("graph_data.pt"))[:3]
    if graph_paths:
        check_graph_files(graph_paths)
    else:
        print("No graph_data.pt files found.")
    print()

    # 第四步：只读取前 3 个 .s4p 做快速检查。
    s4p_paths = sorted(data_root.rglob("*.s4p"))[:3]
    if s4p_paths:
        check_s4p_files(s4p_paths)
    else:
        print("No .s4p files found.")
    print()

    print("Dataset check completed.")


if __name__ == "__main__":
    main()

