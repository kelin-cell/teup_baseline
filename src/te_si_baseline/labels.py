"""Extract and validate the fixed 4-channel label contract from .s4p files."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from te_si_baseline.constants import (
    CHANNEL_NAMES,
    CHANNEL_S_INDICES,
    FREQ_START_GHZ,
    FREQ_STOP_GHZ,
    NUM_CHANNELS,
    NUM_FREQ_POINTS,
    OUTPUT_DIM,
)


def read_s4p(s4p_path: Path):
    """Read one .s4p file and return frequency in GHz plus complex S matrix."""
    # Import scikit-rf only when reading files, so --help can work without it.
    import skrf as rf

    network = rf.Network(str(s4p_path))
    frequency_ghz = network.f / 1e9
    s_matrix = network.s
    return frequency_ghz, s_matrix


def make_frequency_grid(
    start_ghz: float = FREQ_START_GHZ,
    stop_ghz: float = FREQ_STOP_GHZ,
    num_points: int = NUM_FREQ_POINTS,
) -> np.ndarray:
    """Create the fixed target frequency grid used by the baseline."""
    return np.linspace(start_ghz, stop_ghz, num_points)


def complex_to_loss_db(values, eps: float = 1e-12) -> np.ndarray:
    """Convert complex S parameters to loss dB."""
    return -20.0 * np.log10(np.abs(values) + eps)


def _interpolate_channels(
    source_freq_ghz: np.ndarray,
    source_y: np.ndarray,
    target_freq_ghz: np.ndarray,
) -> np.ndarray:
    """Linearly interpolate each label channel to the target frequency grid."""
    interpolated_channels = []
    for channel_index in range(source_y.shape[1]):
        channel_y = np.interp(target_freq_ghz, source_freq_ghz, source_y[:, channel_index])
        interpolated_channels.append(channel_y)
    return np.stack(interpolated_channels, axis=1)


def extract_basic_4ch_label(s4p_path: Path, target_freq_ghz=None):
    """Extract fixed-order S11/S21/S12/S22 loss dB labels from one .s4p file."""
    s4p_path = Path(s4p_path)
    source_freq_ghz, s_matrix = read_s4p(s4p_path)

    if target_freq_ghz is None:
        target_freq_ghz = make_frequency_grid()
    else:
        target_freq_ghz = np.asarray(target_freq_ghz, dtype=float)

    # Contract:
    # y[:, 0] = S11_loss_db = -20 * log10(abs(s[:, 0, 0]) + eps)
    # y[:, 1] = S21_loss_db = -20 * log10(abs(s[:, 1, 0]) + eps)
    # y[:, 2] = S12_loss_db = -20 * log10(abs(s[:, 0, 1]) + eps)
    # y[:, 3] = S22_loss_db = -20 * log10(abs(s[:, 1, 1]) + eps)
    channel_values = []
    for channel_name in CHANNEL_NAMES:
        row_index, col_index = CHANNEL_S_INDICES[channel_name]
        channel_values.append(complex_to_loss_db(s_matrix[:, row_index, col_index]))

    y_source = np.stack(channel_values, axis=1)

    same_grid = (
        source_freq_ghz.shape == target_freq_ghz.shape
        and np.allclose(source_freq_ghz, target_freq_ghz)
    )
    if same_grid:
        y = y_source
    else:
        y = _interpolate_channels(source_freq_ghz, y_source, target_freq_ghz)

    return target_freq_ghz, y, CHANNEL_NAMES.copy()


def validate_label_array(y) -> tuple[bool, str]:
    """Check whether a label array satisfies the fixed [300, 4] contract."""
    y = np.asarray(y)

    if y.ndim != 2:
        return False, f"Expected a 2D array, got ndim={y.ndim}"

    expected_shape = (NUM_FREQ_POINTS, NUM_CHANNELS)
    if y.shape != expected_shape:
        return False, f"Expected shape {expected_shape}, got {y.shape}"

    if not np.isfinite(y).all():
        return False, "Label array contains nan or inf"

    return True, "OK"


def flatten_label(y) -> np.ndarray:
    """Flatten [300, 4] labels to [1200] using row-major frequency-first order."""
    y = np.asarray(y)
    is_valid, message = validate_label_array(y)
    if not is_valid:
        raise ValueError(f"Cannot flatten label: {message}")

    # Row-major order means:
    # freq0_S11, freq0_S21, freq0_S12, freq0_S22,
    # freq1_S11, freq1_S21, ...
    y_flat = y.reshape(-1)
    if y_flat.shape != (OUTPUT_DIM,):
        raise ValueError(f"Expected flattened shape ({OUTPUT_DIM},), got {y_flat.shape}")
    return y_flat


def unflatten_label(y_flat) -> np.ndarray:
    """Restore [1200] labels back to [300, 4] using the same row-major order."""
    y_flat = np.asarray(y_flat)
    if y_flat.shape != (OUTPUT_DIM,):
        raise ValueError(f"Expected flat label shape ({OUTPUT_DIM},), got {y_flat.shape}")

    return y_flat.reshape(NUM_FREQ_POINTS, NUM_CHANNELS)

