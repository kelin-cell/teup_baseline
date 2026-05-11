"""Simple NumPy metrics for minimal baseline evaluation."""

from __future__ import annotations

import numpy as np


def mse_np(pred, true) -> float:
    """Return overall mean squared error."""
    pred = np.asarray(pred)
    true = np.asarray(true)
    return float(np.mean((pred - true) ** 2))


def mae_np(pred, true) -> float:
    """Return overall mean absolute error."""
    pred = np.asarray(pred)
    true = np.asarray(true)
    return float(np.mean(np.abs(pred - true)))


def rmse_np(pred, true) -> float:
    """Return overall root mean squared error."""
    return float(np.sqrt(mse_np(pred, true)))


def channel_metrics(pred_curve, true_curve, channel_names: list[str]) -> dict:
    """Return MSE, MAE, and RMSE for each label channel."""
    pred_curve = np.asarray(pred_curve)
    true_curve = np.asarray(true_curve)

    if pred_curve.shape != true_curve.shape:
        raise ValueError(f"pred_curve shape {pred_curve.shape} != true_curve shape {true_curve.shape}")

    if pred_curve.ndim != 3:
        raise ValueError(f"Expected pred_curve shape [num_samples, 300, 4], got {pred_curve.shape}")

    num_channels = pred_curve.shape[2]
    if num_channels != len(channel_names):
        raise ValueError(
            f"Curve channel count {num_channels} does not match len(channel_names)={len(channel_names)}"
        )

    results = {}
    for channel_index, channel_name in enumerate(channel_names):
        pred_channel = pred_curve[:, :, channel_index]
        true_channel = true_curve[:, :, channel_index]
        results[channel_name] = {
            "mse": mse_np(pred_channel, true_channel),
            "mae": mae_np(pred_channel, true_channel),
            "rmse": rmse_np(pred_channel, true_channel),
        }

    return results

