from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from te_si_baseline.labels10 import (
    CHANNEL10_NAMES,
    NUM_CHANNELS_10,
    NUM_FREQ_POINTS_10,
    OUTPUT_DIM_10,
)


class ChannelYNormalizer10:
    """
    Per-channel y normalizer for company-style 10-channel SI curves.

    Shape:
        y_curve: [N, 300, 10]
        y_flat:  [N, 3000]

    Normalization:
        y_norm = (y - channel_mean) / channel_std

    Stats must be computed from train split only.
    """

    def __init__(self, channel_mean, channel_std, channel_names=None):
        self.channel_mean = np.asarray(channel_mean, dtype=np.float32)
        self.channel_std = np.asarray(channel_std, dtype=np.float32)

        if self.channel_mean.shape != (NUM_CHANNELS_10,):
            raise ValueError(
                f"channel_mean must have shape ({NUM_CHANNELS_10},), got {self.channel_mean.shape}"
            )

        if self.channel_std.shape != (NUM_CHANNELS_10,):
            raise ValueError(
                f"channel_std must have shape ({NUM_CHANNELS_10},), got {self.channel_std.shape}"
            )

        self.channel_std = np.maximum(self.channel_std, 1e-6)

        if channel_names is None:
            self.channel_names = CHANNEL10_NAMES
        else:
            self.channel_names = [str(x) for x in channel_names]

        if self.channel_names != CHANNEL10_NAMES:
            raise ValueError(
                f"Channel names mismatch. Expected {CHANNEL10_NAMES}, got {self.channel_names}"
            )

    @classmethod
    def from_npz(cls, path: str | Path):
        """Load channel mean/std from y_stats10_train.npz."""
        path = Path(path)
        data = np.load(path, allow_pickle=True)

        channel_mean = data["channel_mean"]
        channel_std = data["channel_std"]
        channel_names = [str(x) for x in data["channel_names"].tolist()]

        return cls(
            channel_mean=channel_mean,
            channel_std=channel_std,
            channel_names=channel_names,
        )

    def normalize_curve_np(self, y_curve: np.ndarray) -> np.ndarray:
        """
        Normalize y_curve.

        Accepts:
            [300, 10] or [N, 300, 10]

        Returns same shape.
        """
        y_curve = np.asarray(y_curve, dtype=np.float32)

        if y_curve.shape[-2:] != (NUM_FREQ_POINTS_10, NUM_CHANNELS_10):
            raise ValueError(f"Expected last dims (300, 10), got {y_curve.shape}")

        mean = self.channel_mean.reshape(1, NUM_CHANNELS_10)
        std = self.channel_std.reshape(1, NUM_CHANNELS_10)

        return (y_curve - mean) / std

    def denormalize_curve_np(self, y_norm_curve: np.ndarray) -> np.ndarray:
        """
        Denormalize y_norm_curve.

        Accepts:
            [300, 10] or [N, 300, 10]

        Returns same shape in original company-style negative dB.
        """
        y_norm_curve = np.asarray(y_norm_curve, dtype=np.float32)

        if y_norm_curve.shape[-2:] != (NUM_FREQ_POINTS_10, NUM_CHANNELS_10):
            raise ValueError(f"Expected last dims (300, 10), got {y_norm_curve.shape}")

        mean = self.channel_mean.reshape(1, NUM_CHANNELS_10)
        std = self.channel_std.reshape(1, NUM_CHANNELS_10)

        return y_norm_curve * std + mean

    def normalize_flat_torch(self, y_flat: torch.Tensor) -> torch.Tensor:
        """
        Normalize flattened y.

        Accepts:
            [B, 3000]

        Returns:
            [B, 3000]
        """
        if y_flat.ndim != 2 or y_flat.shape[1] != OUTPUT_DIM_10:
            raise ValueError(f"Expected y_flat shape [B, {OUTPUT_DIM_10}], got {tuple(y_flat.shape)}")

        device = y_flat.device
        dtype = y_flat.dtype

        mean = torch.as_tensor(self.channel_mean, dtype=dtype, device=device).view(1, 1, NUM_CHANNELS_10)
        std = torch.as_tensor(self.channel_std, dtype=dtype, device=device).view(1, 1, NUM_CHANNELS_10)

        y_curve = y_flat.view(-1, NUM_FREQ_POINTS_10, NUM_CHANNELS_10)
        y_norm_curve = (y_curve - mean) / std

        return y_norm_curve.reshape(-1, OUTPUT_DIM_10)

    def denormalize_flat_torch(self, y_norm_flat: torch.Tensor) -> torch.Tensor:
        """
        Denormalize flattened prediction.

        Accepts:
            [B, 3000]

        Returns:
            [B, 3000] in original company-style negative dB.
        """
        if y_norm_flat.ndim != 2 or y_norm_flat.shape[1] != OUTPUT_DIM_10:
            raise ValueError(f"Expected y_norm_flat shape [B, {OUTPUT_DIM_10}], got {tuple(y_norm_flat.shape)}")

        device = y_norm_flat.device
        dtype = y_norm_flat.dtype

        mean = torch.as_tensor(self.channel_mean, dtype=dtype, device=device).view(1, 1, NUM_CHANNELS_10)
        std = torch.as_tensor(self.channel_std, dtype=dtype, device=device).view(1, 1, NUM_CHANNELS_10)

        y_norm_curve = y_norm_flat.view(-1, NUM_FREQ_POINTS_10, NUM_CHANNELS_10)
        y_curve = y_norm_curve * std + mean

        return y_curve.reshape(-1, OUTPUT_DIM_10)

    def to_dict(self) -> dict:
        return {
            "channel_names": self.channel_names,
            "channel_mean": self.channel_mean.astype(float).tolist(),
            "channel_std": self.channel_std.astype(float).tolist(),
            "normalization_type": "per_channel_10ch",
            "label_sign": "company-style negative dB = 20 * log10(abs(Sij))",
        }
