from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from te_si_baseline.constants import (  # noqa: E402
    CHANNEL_NAMES,
    FREQ_START_GHZ,
    FREQ_STOP_GHZ,
    NUM_CHANNELS,
    NUM_FREQ_POINTS,
)


def make_frequency_grid() -> np.ndarray:
    """Return the fixed frequency grid used by the baseline."""
    return np.linspace(FREQ_START_GHZ, FREQ_STOP_GHZ, NUM_FREQ_POINTS)


def to_float(value):
    """Convert numpy scalar to Python float for JSON saving."""
    return float(np.asarray(value))


def summarize_values(values: np.ndarray) -> dict:
    """Return common summary statistics for a 1D array."""
    values = np.asarray(values, dtype=float).reshape(-1)
    return {
        "mean": to_float(np.mean(values)),
        "std": to_float(np.std(values)),
        "q1": to_float(np.percentile(values, 25)),
        "median": to_float(np.percentile(values, 50)),
        "q3": to_float(np.percentile(values, 75)),
        "p90": to_float(np.percentile(values, 90)),
        "p95": to_float(np.percentile(values, 95)),
        "max": to_float(np.max(values)),
    }


def basic_error_metrics(pred: np.ndarray, true: np.ndarray) -> dict:
    """Compute MSE, MAE, and RMSE."""
    err = pred - true
    mse = np.mean(err ** 2)
    mae = np.mean(np.abs(err))
    rmse = np.sqrt(mse)
    return {
        "mse": to_float(mse),
        "mae": to_float(mae),
        "rmse": to_float(rmse),
    }


def relative_error_percent(pred: np.ndarray, true: np.ndarray, offset: float = 5.0) -> np.ndarray:
    """
    Company-style relative error.

    We use:
        abs(pred - true) / (abs(true) + 5) * 100

    The +5 follows the form shown in the company material and avoids exploding
    relative error when the target value is close to zero.
    """
    return np.abs(pred - true) / (np.abs(true) + offset) * 100.0


def per_channel_metrics(pred: np.ndarray, true: np.ndarray, channel_names: list[str]) -> dict:
    """Compute per-channel MSE, MAE, RMSE, and relative error."""
    result = {}
    rel = relative_error_percent(pred, true)

    for c, name in enumerate(channel_names):
        result[name] = {
            **basic_error_metrics(pred[:, :, c], true[:, :, c]),
            "relative_error_percent": summarize_values(rel[:, :, c]),
        }

    return result


def make_band_mask(freq: np.ndarray, band_start: float, band_stop: float) -> np.ndarray:
    """Return boolean mask for a frequency band."""
    return (freq >= band_start) & (freq <= band_stop)


def make_resonance_mask(
    true: np.ndarray,
    freq: np.ndarray,
    percentile: float = 95.0,
    window_ghz: float = 1.0,
) -> np.ndarray:
    """
    Create a simple resonance-region mask.

    For each sample and channel:
    1. Compute absolute slope of the true curve.
    2. Select top percentile slope points.
    3. Expand each selected point by +/- window_ghz.

    Output shape: [num_samples, 300, 4]
    """
    num_samples, num_freq, num_channels = true.shape
    mask = np.zeros_like(true, dtype=bool)

    df = float(np.mean(np.diff(freq)))
    window_points = max(1, int(round(window_ghz / df)))

    for i in range(num_samples):
        for c in range(num_channels):
            y = true[i, :, c]
            slope = np.abs(np.gradient(y, freq))

            threshold = np.percentile(slope, percentile)
            peak_indices = np.where(slope >= threshold)[0]

            for idx in peak_indices:
                left = max(0, idx - window_points)
                right = min(num_freq, idx + window_points + 1)
                mask[i, left:right, c] = True

    return mask


def resonance_metrics(
    pred: np.ndarray,
    true: np.ndarray,
    freq: np.ndarray,
    channel_names: list[str],
    percentile: float = 95.0,
    window_ghz: float = 1.0,
    relative_offset: float = 5.0,
) -> dict:
    """Compute resonance-area MAE and relative error."""
    mask = make_resonance_mask(
        true=true,
        freq=freq,
        percentile=percentile,
        window_ghz=window_ghz,
    )

    abs_err = np.abs(pred - true)
    rel_err = relative_error_percent(pred, true, offset=relative_offset)

    result = {
        "mask_ratio": to_float(mask.mean()),
        "overall": {
            "mae_db": to_float(abs_err[mask].mean()),
            "relative_error_percent": summarize_values(rel_err[mask]),
        },
        "per_channel": {},
    }

    for c, name in enumerate(channel_names):
        ch_mask = mask[:, :, c]
        result["per_channel"][name] = {
            "mae_db": to_float(abs_err[:, :, c][ch_mask].mean()),
            "relative_error_percent": summarize_values(rel_err[:, :, c][ch_mask]),
            "mask_ratio": to_float(ch_mask.mean()),
        }

    return result


def smooth_and_oscillation_metrics(
    pred: np.ndarray,
    true: np.ndarray,
    freq: np.ndarray,
    channel_names: list[str],
    smooth_tau: float = 2.0,
    osc_alpha: float = 10.0,
) -> dict:
    """
    Approximate company-style smooth loss and oscillation loss.

    Smooth regions are defined from the true curve:
        abs(d2 true / df2) <= smooth_tau

    Smooth loss:
        mean((d2 pred / df2)^2) over smooth regions

    Oscillation loss:
        mean(delta soft-sign(first difference of pred)^2)
        over smooth regions.
    """
    num_samples, num_freq, num_channels = pred.shape

    smooth_loss_values = []
    osc_loss_values = []
    per_channel = {}

    for c, name in enumerate(channel_names):
        ch_smooth_values = []
        ch_osc_values = []

        for i in range(num_samples):
            y_true = true[i, :, c]
            y_pred = pred[i, :, c]

            true_d1 = np.gradient(y_true, freq)
            true_d2 = np.gradient(true_d1, freq)

            pred_d1 = np.gradient(y_pred, freq)
            pred_d2 = np.gradient(pred_d1, freq)

            smooth_mask = np.abs(true_d2) <= smooth_tau

            if np.any(smooth_mask):
                smooth_value = np.mean((pred_d2[smooth_mask]) ** 2)
                ch_smooth_values.append(smooth_value)
                smooth_loss_values.append(smooth_value)

            # Oscillation uses first differences and sign changes.
            dy_pred = np.diff(y_pred)
            soft_sign = np.tanh(osc_alpha * dy_pred)
            delta_sign = np.diff(soft_sign)

            # delta_sign has length num_freq - 2, align with middle smooth mask.
            osc_mask = smooth_mask[1:-1]
            if np.any(osc_mask):
                osc_value = np.mean((delta_sign[osc_mask]) ** 2)
                ch_osc_values.append(osc_value)
                osc_loss_values.append(osc_value)

        per_channel[name] = {
            "smooth_loss": to_float(np.mean(ch_smooth_values)) if ch_smooth_values else None,
            "oscillation_loss": to_float(np.mean(ch_osc_values)) if ch_osc_values else None,
        }

    return {
        "overall": {
            "smooth_loss": to_float(np.mean(smooth_loss_values)) if smooth_loss_values else None,
            "oscillation_loss": to_float(np.mean(osc_loss_values)) if osc_loss_values else None,
        },
        "per_channel": per_channel,
        "smooth_tau": smooth_tau,
        "osc_alpha": osc_alpha,
    }


def worst_samples(pred: np.ndarray, true: np.ndarray, channel_names: list[str], top_k: int = 10) -> list[dict]:
    """Find worst samples by average MAE across frequency and channel."""
    abs_err = np.abs(pred - true)
    sample_mae = abs_err.mean(axis=(1, 2))
    channel_mae = abs_err.mean(axis=1)

    order = np.argsort(-sample_mae)
    rows = []

    for rank, idx in enumerate(order[:top_k], start=1):
        row = {
            "rank": rank,
            "sample_index": int(idx),
            "mae": to_float(sample_mae[idx]),
            "per_channel_mae": {
                str(name): to_float(channel_mae[idx, c])
                for c, name in enumerate(channel_names)
            },
        }
        rows.append(row)

    return rows


def load_predictions(path: Path):
    """Load predictions.npz and validate shape."""
    data = np.load(path, allow_pickle=True)

    pred = data["pred_curves"]
    true = data["true_curves"]
    channel_names = [str(x) for x in data["channel_names"].tolist()]

    expected_shape_tail = (NUM_FREQ_POINTS, NUM_CHANNELS)

    if pred.shape[1:] != expected_shape_tail:
        raise ValueError(f"pred_curves shape should be [N, 300, 4], got {pred.shape}")

    if true.shape[1:] != expected_shape_tail:
        raise ValueError(f"true_curves shape should be [N, 300, 4], got {true.shape}")

    if channel_names != CHANNEL_NAMES:
        raise ValueError(
            "Channel names mismatch. "
            f"Expected {CHANNEL_NAMES}, got {channel_names}"
        )

    return pred.astype(float), true.astype(float), channel_names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--predictions",
        type=str,
        default="outputs/experiments/baseline_graphsage_seed42_ep100/eval_test/predictions.npz",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Default: save next to predictions.npz as company_style_metrics.json",
    )
    parser.add_argument("--band-start", type=float, default=36.0)
    parser.add_argument("--band-stop", type=float, default=48.0)
    parser.add_argument("--relative-offset", type=float, default=5.0)
    parser.add_argument("--resonance-percentile", type=float, default=95.0)
    parser.add_argument("--resonance-window-ghz", type=float, default=1.0)
    parser.add_argument("--smooth-tau", type=float, default=2.0)
    parser.add_argument("--osc-alpha", type=float, default=10.0)
    parser.add_argument("--top-k-worst", type=int, default=10)
    args = parser.parse_args()

    predictions_path = Path(args.predictions)
    if args.output is None:
        output_path = predictions_path.parent / "company_style_metrics.json"
    else:
        output_path = Path(args.output)

    pred, true, channel_names = load_predictions(predictions_path)
    freq = make_frequency_grid()

    rel_full = relative_error_percent(pred, true, offset=args.relative_offset)

    band_mask = make_band_mask(freq, args.band_start, args.band_stop)
    pred_band = pred[:, band_mask, :]
    true_band = true[:, band_mask, :]
    rel_band = relative_error_percent(pred_band, true_band, offset=args.relative_offset)

    result = {
        "predictions_path": str(predictions_path),
        "num_samples": int(pred.shape[0]),
        "frequency_range_ghz": [FREQ_START_GHZ, FREQ_STOP_GHZ],
        "num_freq_points": NUM_FREQ_POINTS,
        "channel_names": channel_names,
        "basic_metrics_full_range": basic_error_metrics(pred, true),
        "relative_error_percent_full_range": summarize_values(rel_full),
        "per_channel_full_range": per_channel_metrics(pred, true, channel_names),
        "band_36_48_ghz": {
            "band_start_ghz": args.band_start,
            "band_stop_ghz": args.band_stop,
            "num_band_points": int(band_mask.sum()),
            "basic_metrics": basic_error_metrics(pred_band, true_band),
            "relative_error_percent": summarize_values(rel_band),
            "per_channel": per_channel_metrics(pred_band, true_band, channel_names),
        },
        "resonance_metrics": resonance_metrics(
            pred=pred,
            true=true,
            freq=freq,
            channel_names=channel_names,
            percentile=args.resonance_percentile,
            window_ghz=args.resonance_window_ghz,
            relative_offset=args.relative_offset,
        ),
        "smooth_and_oscillation_metrics": smooth_and_oscillation_metrics(
            pred=pred,
            true=true,
            freq=freq,
            channel_names=channel_names,
            smooth_tau=args.smooth_tau,
            osc_alpha=args.osc_alpha,
        ),
        "worst_samples": worst_samples(
            pred=pred,
            true=true,
            channel_names=channel_names,
            top_k=args.top_k_worst,
        ),
        "notes": {
            "relative_error_formula": "abs(pred - true) / (abs(true) + 5) * 100",
            "resonance_mask": "top slope percentile on true curve, expanded by +/- window_ghz",
            "label_contract": "channels are S11, S21, S12, S22 loss dB in row-major flatten order",
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("Company-style metrics completed.")
    print(f"Predictions: {predictions_path}")
    print(f"Samples: {pred.shape[0]}")
    print(f"Output: {output_path}")

    print("\nFull-range basic metrics:")
    print(f"  MAE:  {result['basic_metrics_full_range']['mae']:.6f}")
    print(f"  RMSE: {result['basic_metrics_full_range']['rmse']:.6f}")
    print(f"  Mean Relative Error (%): {result['relative_error_percent_full_range']['mean']:.6f}")
    print(f"  Relative Error Q1/Q3 (%): "
          f"{result['relative_error_percent_full_range']['q1']:.6f} / "
          f"{result['relative_error_percent_full_range']['q3']:.6f}")

    print("\n36-48 GHz metrics:")
    print(f"  MAE:  {result['band_36_48_ghz']['basic_metrics']['mae']:.6f}")
    print(f"  RMSE: {result['band_36_48_ghz']['basic_metrics']['rmse']:.6f}")
    print(f"  Mean Relative Error (%): "
          f"{result['band_36_48_ghz']['relative_error_percent']['mean']:.6f}")

    print("\nResonance metrics:")
    print(f"  Resonance MAE (dB): "
          f"{result['resonance_metrics']['overall']['mae_db']:.6f}")
    print(f"  Resonance Mean Relative Error (%): "
          f"{result['resonance_metrics']['overall']['relative_error_percent']['mean']:.6f}")

    print("\nSmooth / Oscillation:")
    print(f"  Smooth loss: "
          f"{result['smooth_and_oscillation_metrics']['overall']['smooth_loss']}")
    print(f"  Oscillation loss: "
          f"{result['smooth_and_oscillation_metrics']['overall']['oscillation_loss']}")

    print("\nWorst samples:")
    for row in result["worst_samples"]:
        print(f"  Rank {row['rank']}: sample_index={row['sample_index']}, MAE={row['mae']:.6f}")


if __name__ == "__main__":
    main()
