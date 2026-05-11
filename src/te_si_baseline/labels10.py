from __future__ import annotations

from pathlib import Path

import numpy as np
import skrf as rf


# Company-style 10 SI curves.
# Important:
# - dB sign follows company-style plots: 20 * log10(abs(S)).
# - Most values should be negative dB.
# - S matrix convention in scikit-rf is s[:, output_port, input_port].
# - Port numbers below are 1-based in names, 0-based in indices.

CHANNEL10_NAMES = [
    "RL1_db",
    "RL2_db",
    "RL3_db",
    "RL4_db",
    "IL13_db",
    "IL24_db",
    "FEXT14_db",
    "FEXT23_db",
    "NEXT12_db",
    "NEXT34_db",
]

CHANNEL10_S_INDICES = {
    # Return loss
    "RL1_db": (0, 0),   # S11
    "RL2_db": (1, 1),   # S22
    "RL3_db": (2, 2),   # S33
    "RL4_db": (3, 3),   # S44

    # Insertion loss, main through paths
    "IL13_db": (2, 0),  # S31: port 1 -> port 3
    "IL24_db": (3, 1),  # S42: port 2 -> port 4

    # Far-end crosstalk
    "FEXT14_db": (3, 0),  # S41: port 1 -> port 4
    "FEXT23_db": (2, 1),  # S32: port 2 -> port 3

    # Near-end crosstalk
    "NEXT12_db": (1, 0),  # S21: port 1 -> port 2
    "NEXT34_db": (3, 2),  # S43: port 3 -> port 4
}

NUM_FREQ_POINTS_10 = 300
NUM_CHANNELS_10 = 10
OUTPUT_DIM_10 = NUM_FREQ_POINTS_10 * NUM_CHANNELS_10
FREQ_START_GHZ_10 = 0.2
FREQ_STOP_GHZ_10 = 60.0


def make_frequency_grid10(
    start_ghz: float = FREQ_START_GHZ_10,
    stop_ghz: float = FREQ_STOP_GHZ_10,
    num_points: int = NUM_FREQ_POINTS_10,
) -> np.ndarray:
    """Return fixed 0.2-60 GHz frequency grid."""
    return np.linspace(start_ghz, stop_ghz, num_points)


def read_s4p10(s4p_path: str | Path):
    """Read .s4p file and return frequency GHz and complex S matrix."""
    s4p_path = Path(s4p_path)
    ntwk = rf.Network(str(s4p_path))

    freq_ghz = ntwk.f / 1e9
    s_matrix = ntwk.s

    if s_matrix.ndim != 3 or s_matrix.shape[1:] != (4, 4):
        raise ValueError(f"Expected s_matrix shape [F, 4, 4], got {s_matrix.shape}")

    return freq_ghz, s_matrix


def complex_to_company_db(values: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Convert complex S-parameter to company-style dB.

    Company-style plots use negative dB:
        20 * log10(abs(Sij) + eps)

    This is different from our earlier positive loss dB:
        -20 * log10(abs(Sij) + eps)
    """
    return 20.0 * np.log10(np.abs(values) + eps)


def extract_company_10ch_label(
    s4p_path: str | Path,
    target_freq_ghz: np.ndarray | None = None,
):
    """
    Extract company-style 10-channel SI labels.

    Output:
        target_freq_ghz: [300]
        y: [300, 10]
        channel_names: list[str]

    Channel order:
        RL1, RL2, RL3, RL4,
        IL13, IL24,
        FEXT14, FEXT23,
        NEXT12, NEXT34
    """
    if target_freq_ghz is None:
        target_freq_ghz = make_frequency_grid10()

    freq_ghz, s_matrix = read_s4p10(s4p_path)

    curves = []

    for name in CHANNEL10_NAMES:
        out_idx, in_idx = CHANNEL10_S_INDICES[name]
        raw_complex = s_matrix[:, out_idx, in_idx]
        raw_db = complex_to_company_db(raw_complex)

        if len(freq_ghz) != len(target_freq_ghz) or not np.allclose(freq_ghz, target_freq_ghz):
            curve = np.interp(target_freq_ghz, freq_ghz, raw_db)
        else:
            curve = raw_db

        curves.append(curve)

    y = np.stack(curves, axis=1).astype(np.float32)

    return target_freq_ghz, y, CHANNEL10_NAMES


def validate_label10_array(y: np.ndarray):
    """Validate [300, 10] label array."""
    if not isinstance(y, np.ndarray):
        return False, f"y is not numpy array: {type(y)}"

    if y.shape != (NUM_FREQ_POINTS_10, NUM_CHANNELS_10):
        return False, f"bad shape: expected {(NUM_FREQ_POINTS_10, NUM_CHANNELS_10)}, got {y.shape}"

    if not np.isfinite(y).all():
        return False, "y contains nan or inf"

    return True, "OK"


def flatten_label10(y: np.ndarray) -> np.ndarray:
    """
    Flatten [300, 10] to [3000] using row-major order.

    Order:
        freq0_RL1, freq0_RL2, ..., freq0_NEXT34,
        freq1_RL1, ...
    """
    ok, msg = validate_label10_array(y)
    if not ok:
        raise ValueError(f"Invalid y for flatten_label10: {msg}")

    return y.reshape(-1).astype(np.float32)


def unflatten_label10(y_flat: np.ndarray) -> np.ndarray:
    """Unflatten [3000] back to [300, 10]."""
    y_flat = np.asarray(y_flat, dtype=np.float32)

    if y_flat.shape != (OUTPUT_DIM_10,):
        raise ValueError(f"Expected shape {(OUTPUT_DIM_10,)}, got {y_flat.shape}")

    return y_flat.reshape(NUM_FREQ_POINTS_10, NUM_CHANNELS_10)
