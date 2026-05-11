from __future__ import annotations

import copy
import warnings
from pathlib import Path

import torch
from sklearn.exceptions import InconsistentVersionWarning
from torch_geometric.data import Data

from te_si_baseline.labels10 import (
    CHANNEL10_NAMES,
    OUTPUT_DIM_10,
    extract_company_10ch_label,
    flatten_label10,
)


warnings.filterwarnings("ignore", category=InconsistentVersionWarning)


class TESIGraphDataset10:
    """
    Dataset for company-style 10-channel SI prediction.

    Each sample returns a PyG Data object with:
        x: node features
        edge_index: graph edges
        edge_attr: edge features
        y: [1, 3000]
        y_curve: [1, 300, 10]
        sample_name: str

    Label channels:
        RL1, RL2, RL3, RL4,
        IL13, IL24,
        FEXT14, FEXT23,
        NEXT12, NEXT34

    Label sign:
        company-style negative dB = 20 * log10(abs(Sij))
    """

    def __init__(
        self,
        data_root,
        max_samples=None,
        sample_names=None,
        node_feature_dim=None,
        node_feature_policy="pad",
        verbose=True,
    ):
        self.data_root = Path(data_root)
        self.max_samples = max_samples
        self.sample_names = sample_names
        self.node_feature_dim = node_feature_dim
        self.node_feature_policy = node_feature_policy
        self.verbose = verbose

        if self.node_feature_policy != "pad":
            raise ValueError("TESIGraphDataset10 currently only supports node_feature_policy='pad'")

        self.samples = []
        self.skipped_missing_s4p = 0
        self.skipped_missing_graph = 0

        self._collect_samples()

        if self.verbose:
            print(f"TESIGraphDataset10 found {len(self.samples)} valid samples under {self.data_root.resolve()}")
            print(f"Skipped folders missing graph_data.pt: {self.skipped_missing_graph}")
            print(f"Skipped folders missing .s4p: {self.skipped_missing_s4p}")
            if self.node_feature_dim is not None:
                print(f"node_feature_dim: {self.node_feature_dim}")
                print(f"node_feature_policy: {self.node_feature_policy}")
            if self.sample_names is not None:
                print(f"sample_names_filter_count: {len(self.sample_names)}")

    def _collect_samples(self):
        if not self.data_root.exists():
            raise FileNotFoundError(f"data_root does not exist: {self.data_root}")

        sample_name_set = None
        if self.sample_names is not None:
            sample_name_set = set(self.sample_names)

        folders = sorted([p for p in self.data_root.iterdir() if p.is_dir()])

        for folder in folders:
            sample_name = folder.name

            if sample_name_set is not None and sample_name not in sample_name_set:
                continue

            graph_path = folder / "graph_data.pt"
            if not graph_path.exists():
                self.skipped_missing_graph += 1
                continue

            s4p_files = sorted(folder.glob("*.s4p"))
            if not s4p_files:
                self.skipped_missing_s4p += 1
                continue

            self.samples.append(
                {
                    "sample_name": sample_name,
                    "graph_path": graph_path,
                    "s4p_path": s4p_files[0],
                }
            )

            if self.max_samples is not None and len(self.samples) >= self.max_samples:
                break

        if sample_name_set is not None:
            found_names = {s["sample_name"] for s in self.samples}
            missing = sorted(sample_name_set - found_names)
            if missing:
                raise ValueError(
                    f"{len(missing)} requested sample_names were not found as valid samples. "
                    f"First missing names: {missing[:5]}"
                )

    def __len__(self):
        return len(self.samples)

    def _load_graph_data(self, graph_path: Path) -> Data:
        obj = torch.load(graph_path, map_location="cpu", weights_only=False)

        if isinstance(obj, Data):
            data = obj
        elif isinstance(obj, dict) and "data" in obj:
            data = obj["data"]
        else:
            raise ValueError(f"Unsupported graph_data.pt format at {graph_path}: {type(obj)}")

        data = copy.copy(data)

        if not hasattr(data, "x") or data.x is None:
            raise ValueError(f"graph has no x: {graph_path}")

        if not hasattr(data, "edge_index") or data.edge_index is None:
            raise ValueError(f"graph has no edge_index: {graph_path}")

        return data

    def _fix_node_feature_dim(self, data: Data, sample_name: str) -> Data:
        if self.node_feature_dim is None:
            return data

        x = data.x

        if x.ndim != 2:
            raise ValueError(f"{sample_name}: data.x should be 2D, got {tuple(x.shape)}")

        current_dim = x.shape[1]
        target_dim = self.node_feature_dim

        if current_dim == target_dim:
            return data

        if current_dim < target_dim:
            pad_dim = target_dim - current_dim
            pad = torch.zeros((x.shape[0], pad_dim), dtype=x.dtype)
            data.x = torch.cat([x, pad], dim=1)
            return data

        raise ValueError(
            f"{sample_name}: node feature dim {current_dim} > target dim {target_dim}. "
            "Refuse to truncate features."
        )

    def __getitem__(self, idx):
        sample = self.samples[idx]
        sample_name = sample["sample_name"]

        data = self._load_graph_data(sample["graph_path"])
        data = self._fix_node_feature_dim(data, sample_name)

        freq, y_curve, channel_names = extract_company_10ch_label(sample["s4p_path"])

        if list(channel_names) != list(CHANNEL10_NAMES):
            raise ValueError(f"{sample_name}: channel mismatch {channel_names} != {CHANNEL10_NAMES}")

        y_flat = flatten_label10(y_curve)

        data.y = torch.tensor(y_flat, dtype=torch.float32).reshape(1, -1)
        data.y_curve = torch.tensor(y_curve, dtype=torch.float32).unsqueeze(0)

        if data.y.shape[-1] != OUTPUT_DIM_10:
            raise ValueError(f"{sample_name}: y last dim should be {OUTPUT_DIM_10}, got {data.y.shape}")

        data.sample_name = sample_name
        data.s4p_path = str(sample["s4p_path"])
        data.graph_path = str(sample["graph_path"])

        return data

    def get_summary(self):
        summary = {
            "data_root": str(self.data_root.resolve()),
            "num_samples": len(self.samples),
            "skipped_missing_graph": self.skipped_missing_graph,
            "skipped_missing_s4p": self.skipped_missing_s4p,
            "node_feature_dim": self.node_feature_dim,
            "node_feature_policy": self.node_feature_policy,
            "channel_names": CHANNEL10_NAMES,
            "output_dim": OUTPUT_DIM_10,
        }

        if self.samples:
            summary["first_sample_name"] = self.samples[0]["sample_name"]
            summary["last_sample_name"] = self.samples[-1]["sample_name"]

        if self.sample_names is not None:
            summary["sample_names_filter_count"] = len(self.sample_names)

        return summary
