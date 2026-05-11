from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from te_si_baseline.constants import CHANNEL_NAMES, NUM_CHANNELS, NUM_FREQ_POINTS, OUTPUT_DIM


class ChannelYNormalizer:
    """
    Per-channel y normalizer for curves with shape [N, 300, 4].

    It uses train-split statistics only:
        y_norm = (y - channel_mean) / channel_std

    channel_mean and channel_std have shape [4].
    """

    def __init__(self, channel_mean, channel_std, channel_names=None):
        self.channel_mean = np.asarray(channel_mean, dtype=np.float32)
        self.channel_std = np.asarray(channel_std, dtype=np.float32)

        if self.channel_mean.shape != (NUM_CHANNELS,):
            raise ValueError(f"channel_mean must have shape ({NUM_CHANNELS},), got {self.channel_mean.shape}")

        if self.channel_std.shape != (NUM_CHANNELS,):
            raise ValueError(f"channel_std must have shape ({NUM_CHANNELS},), got {self.channel_std.shape}")

        self.channel_std = np.maximum(self.channel_std, 1e-6)

        if channel_names is None:
            self.channel_names = CHANNEL_NAMES
        else:
            self.channel_names = [str(x) for x in channel_names]

        if self.channel_names != CHANNEL_NAMES:
            raise ValueError(f"Channel names mismatch. Expected {CHANNEL_NAMES}, got {self.channel_names}")

    @classmethod
    def from_npz(cls, path: str | Path):
        """Load channel mean/std from y_stats_train.npz."""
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
            [300, 4] or [N, 300, 4]

        Returns same shape.
        """
        y_curve = np.asarray(y_curve, dtype=np.float32)

        if y_curve.shape[-2:] != (NUM_FREQ_POINTS, NUM_CHANNELS):
            raise ValueError(f"Expected last dims (300, 4), got {y_curve.shape}")

        return (y_curve - self.channel_mean.reshape(1, NUM_CHANNELS)) / self.channel_std.reshape(1, NUM_CHANNELS)

    def denormalize_curve_np(self, y_norm_curve: np.ndarray) -> np.ndarray:
        """
        Denormalize y_norm_curve.

        Accepts:
            [300, 4] or [N, 300, 4]

        Returns same shape in original dB space.
        """
        y_norm_curve = np.asarray(y_norm_curve, dtype=np.float32)

        if y_norm_curve.shape[-2:] != (NUM_FREQ_POINTS, NUM_CHANNELS):
            raise ValueError(f"Expected last dims (300, 4), got {y_norm_curve.shape}")

        return y_norm_curve * self.channel_std.reshape(1, NUM_CHANNELS) + self.channel_mean.reshape(1, NUM_CHANNELS)

    def normalize_flat_torch(self, y_flat: torch.Tensor) -> torch.Tensor:
        """
        Normalize flattened y.

        Accepts:
            [B, 1200]

        Returns:
            [B, 1200]
        """
        if y_flat.ndim != 2 or y_flat.shape[1] != OUTPUT_DIM:
            raise ValueError(f"Expected y_flat shape [B, {OUTPUT_DIM}], got {tuple(y_flat.shape)}")

        device = y_flat.device
        dtype = y_flat.dtype

        mean = torch.as_tensor(self.channel_mean, dtype=dtype, device=device).view(1, 1, NUM_CHANNELS)
        std = torch.as_tensor(self.channel_std, dtype=dtype, device=device).view(1, 1, NUM_CHANNELS)

        y_curve = y_flat.view(-1, NUM_FREQ_POINTS, NUM_CHANNELS)
        y_norm_curve = (y_curve - mean) / std
        return y_norm_curve.reshape(-1, OUTPUT_DIM)

    def denormalize_flat_torch(self, y_norm_flat: torch.Tensor) -> torch.Tensor:
        """
        Denormalize flattened prediction.

        Accepts:
            [B, 1200]

        Returns:
            [B, 1200] in original dB space.
        """
        if y_norm_flat.ndim != 2 or y_norm_flat.shape[1] != OUTPUT_DIM:
            raise ValueError(f"Expected y_norm_flat shape [B, {OUTPUT_DIM}], got {tuple(y_norm_flat.shape)}")

        device = y_norm_flat.device
        dtype = y_norm_flat.dtype

        mean = torch.as_tensor(self.channel_mean, dtype=dtype, device=device).view(1, 1, NUM_CHANNELS)
        std = torch.as_tensor(self.channel_std, dtype=dtype, device=device).view(1, 1, NUM_CHANNELS)

        y_norm_curve = y_norm_flat.view(-1, NUM_FREQ_POINTS, NUM_CHANNELS)
        y_curve = y_norm_curve * std + mean
        return y_curve.reshape(-1, OUTPUT_DIM)

    def to_dict(self) -> dict:
        """Return JSON-friendly stats."""
        return {
            "channel_names": self.channel_names,
            "channel_mean": self.channel_mean.astype(float).tolist(),
            "channel_std": self.channel_std.astype(float).tolist(),
            "normalization_type": "per_channel",
        }
