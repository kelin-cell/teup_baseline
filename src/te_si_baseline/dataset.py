"""Minimal TE SI graph dataset that combines graph_data.pt with .s4p labels."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from te_si_baseline.constants import OUTPUT_DIM
from te_si_baseline.labels import extract_basic_4ch_label, flatten_label


class TESIGraphDataset(Dataset):
    """Read PyG graph objects and attach fixed 4-channel labels."""

    def __init__(
        self,
        data_root: str | Path,
        max_samples: int | None = None,
        target_freq_ghz: Optional[np.ndarray] = None,
        verbose: bool = True,
        node_feature_dim: int | None = None,
        node_feature_policy: str = "pad",
        sample_names: list[str] | None = None,
    ) -> None:
        """Scan valid samples and keep only paths, not large graph objects."""
        self.data_root = Path(data_root).resolve()
        self.max_samples = max_samples
        self.target_freq_ghz = target_freq_ghz
        self.verbose = verbose
        self.node_feature_dim = node_feature_dim
        self.node_feature_policy = node_feature_policy
        self.sample_names = sample_names
        self.sample_names_filter_count = len(sample_names) if sample_names is not None else None

        if self.node_feature_policy != "pad":
            raise ValueError("Only node_feature_policy='pad' is supported now.")

        self.samples: list[dict] = []
        self.skipped_missing_s4p = 0

        self._scan_samples()
        self._check_missing_requested_samples()

        if self.verbose:
            print(
                f"TESIGraphDataset found {len(self.samples)} valid samples "
                f"under {self.data_root}"
            )
            print(f"Skipped folders missing .s4p: {self.skipped_missing_s4p}")
            print(f"node_feature_dim: {self.node_feature_dim}")
            print(f"node_feature_policy: {self.node_feature_policy}")
            print(f"sample_names_filter_count: {self.sample_names_filter_count}")

    def _scan_samples(self) -> None:
        """Find folders that contain both graph_data.pt and at least one .s4p file."""
        if not self.data_root.exists():
            raise FileNotFoundError(f"data_root does not exist: {self.data_root}")

        if not self.data_root.is_dir():
            raise NotADirectoryError(f"data_root is not a directory: {self.data_root}")

        graph_paths = sorted(self.data_root.rglob("graph_data.pt"))
        allowed_sample_names = set(self.sample_names) if self.sample_names is not None else None
        for graph_pt_path in graph_paths:
            sample_dir = graph_pt_path.parent
            if allowed_sample_names is not None and sample_dir.name not in allowed_sample_names:
                continue

            s4p_paths = sorted(sample_dir.glob("*.s4p"))

            if not s4p_paths:
                self.skipped_missing_s4p += 1
                continue

            self.samples.append(
                {
                    "sample_name": sample_dir.name,
                    "sample_dir": sample_dir,
                    "graph_pt_path": graph_pt_path,
                    "s4p_path": s4p_paths[0],
                }
            )

            if self.max_samples is not None and len(self.samples) >= self.max_samples:
                break

    def _check_missing_requested_samples(self) -> None:
        """Raise a clear error if requested split names were not found."""
        if self.sample_names is None:
            return

        found_names = {sample["sample_name"] for sample in self.samples}
        requested_names = set(self.sample_names)
        missing_names = sorted(requested_names - found_names)
        if missing_names:
            preview = missing_names[:5]
            raise ValueError(
                f"{len(missing_names)} requested sample_names were not found as valid samples. "
                f"Examples: {preview}"
            )

    def __len__(self) -> int:
        """Return number of valid samples."""
        return len(self.samples)

    def _load_graph_data(self, graph_pt_path: Path):
        """Load graph_data.pt and return a PyG Data-like object."""
        raw = torch.load(graph_pt_path, map_location="cpu", weights_only=False)

        if isinstance(raw, dict) and "data" in raw:
            data = raw["data"]
        else:
            data = raw

        if not hasattr(data, "x") or not hasattr(data, "edge_index"):
            raise TypeError(
                "Could not find a PyG Data-like object. Expected raw['data'] "
                "or raw itself to have x and edge_index attributes."
            )

        return data

    def _fix_node_feature_dim(self, data):
        """Pad data.x on the right so every sample has the same node feature dim."""
        if self.node_feature_dim is None:
            return data

        current_dim = data.x.shape[1]
        target_dim = self.node_feature_dim

        if current_dim == target_dim:
            return data

        if current_dim > target_dim:
            raise ValueError(
                f"Sample has node feature dim {current_dim}, which is larger than "
                f"node_feature_dim={target_dim}. Refusing to truncate real features."
            )

        pad_dim = target_dim - current_dim
        zero_pad = data.x.new_zeros((data.x.shape[0], pad_dim))
        data.x = torch.cat([data.x, zero_pad], dim=1)
        return data

    def __getitem__(self, idx: int):
        """Load one graph, pad node features if needed, and attach labels."""
        sample = self.samples[idx]
        data = self._load_graph_data(sample["graph_pt_path"])
        data = self._fix_node_feature_dim(data)

        _, y, channel_names = extract_basic_4ch_label(
            sample["s4p_path"],
            target_freq_ghz=self.target_freq_ghz,
        )
        y_flat = flatten_label(y)

        data.y = torch.tensor(y_flat, dtype=torch.float32).reshape(1, -1)
        data.y_curve = torch.tensor(y, dtype=torch.float32).unsqueeze(0)

        if data.y.shape[-1] != OUTPUT_DIM:
            raise ValueError(f"Expected data.y last dim {OUTPUT_DIM}, got {data.y.shape}")

        data.sample_idx = torch.tensor([idx], dtype=torch.long)
        data.sample_name = str(sample["sample_name"])
        data.s4p_path = str(sample["s4p_path"])
        data.graph_pt_path = str(sample["graph_pt_path"])
        data.label_channel_names = list(channel_names)

        return data

    def get_summary(self) -> dict:
        """Return a compact dataset summary for check scripts."""
        first_sample_name = self.samples[0]["sample_name"] if self.samples else None
        last_sample_name = self.samples[-1]["sample_name"] if self.samples else None

        return {
            "data_root": str(self.data_root),
            "num_samples": len(self.samples),
            "skipped_missing_s4p": self.skipped_missing_s4p,
            "first_sample_name": first_sample_name,
            "last_sample_name": last_sample_name,
            "node_feature_dim": self.node_feature_dim,
            "node_feature_policy": self.node_feature_policy,
            "sample_names_filter_count": self.sample_names_filter_count,
        }
