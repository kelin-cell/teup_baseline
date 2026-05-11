"""Scan graph_data.pt files and report node/edge feature dimensions."""

from __future__ import annotations

import argparse
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def parse_args() -> argparse.Namespace:
    """Read command line arguments."""
    parser = argparse.ArgumentParser(description="Scan graph feature dimensions.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("../product_family_data"),
        help="Path to product_family_data.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=9999,
        help="Maximum number of valid samples to scan.",
    )
    return parser.parse_args()


def suppress_known_sklearn_warning() -> None:
    """Suppress only the known scaler version warning from old graph_data.pt files."""
    try:
        from sklearn.exceptions import InconsistentVersionWarning
    except Exception:
        return
    warnings.filterwarnings("ignore", category=InconsistentVersionWarning)


def find_valid_graph_paths(data_root: Path, max_samples: int) -> list[Path]:
    """Find graph_data.pt files whose folder also contains at least one .s4p."""
    graph_paths = []
    for graph_pt_path in sorted(data_root.rglob("graph_data.pt")):
        if sorted(graph_pt_path.parent.glob("*.s4p")):
            graph_paths.append(graph_pt_path)
        if len(graph_paths) >= max_samples:
            break
    return graph_paths


def load_pyg_data(graph_pt_path: Path, torch):
    """Load graph_data.pt and return raw['data'] when present."""
    raw = torch.load(graph_pt_path, map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "data" in raw:
        return raw["data"]
    return raw


def print_distribution(title: str, counter: Counter, names_by_dim: dict[int, list[str]]) -> None:
    """Print a feature dimension distribution."""
    print(f"{title}:")
    for dim, count in sorted(counter.items()):
        print(f"  {dim}: {count} samples")
        examples = names_by_dim[dim][:3]
        if examples:
            print(f"    examples: {examples}")


def main() -> None:
    """Scan valid graph samples and report feature dimension distributions."""
    args = parse_args()
    data_root = args.data_root.resolve()
    suppress_known_sklearn_warning()

    try:
        import torch
    except ImportError as exc:
        print("[MISSING] torch is required to scan graph_data.pt files.")
        print("          Suggested command: pip install -r requirements-torch-cpu.txt")
        print(f"          {exc}")
        return

    print(f"Data root: {data_root}")
    if not data_root.exists():
        raise FileNotFoundError(f"data-root does not exist: {data_root}")

    graph_paths = find_valid_graph_paths(data_root, args.max_samples)
    if not graph_paths:
        raise FileNotFoundError(f"No valid graph_data.pt + .s4p samples found under {data_root}")

    node_dim_counter: Counter = Counter()
    edge_dim_counter: Counter = Counter()
    node_names_by_dim: dict[int, list[str]] = defaultdict(list)
    edge_names_by_dim: dict[int, list[str]] = defaultdict(list)

    for graph_pt_path in graph_paths:
        data = load_pyg_data(graph_pt_path, torch)
        sample_name = graph_pt_path.parent.name

        if not hasattr(data, "x"):
            print(f"[WARNING] Missing x in {graph_pt_path}")
            continue

        node_dim = int(data.x.shape[1])
        node_dim_counter[node_dim] += 1
        node_names_by_dim[node_dim].append(sample_name)

        edge_attr = getattr(data, "edge_attr", None)
        if edge_attr is not None and getattr(edge_attr, "ndim", 0) >= 2:
            edge_dim = int(edge_attr.shape[1])
            edge_dim_counter[edge_dim] += 1
            edge_names_by_dim[edge_dim].append(sample_name)

    print(f"Scanned valid samples: {sum(node_dim_counter.values())}")
    print_distribution("node feature dim distribution", node_dim_counter, node_names_by_dim)
    print_distribution("edge feature dim distribution", edge_dim_counter, edge_names_by_dim)

    max_dim = max(node_dim_counter)
    print(f"recommended node_feature_dim = {max_dim}")
    if len(node_dim_counter) > 1:
        print("WARNING: multiple node feature dimensions found. Use padding to max_dim.")

    print("Graph feature dimension scan completed.")


if __name__ == "__main__":
    main()

