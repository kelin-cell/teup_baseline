"""Project-wide constants that protect label and output contracts."""

# The four label channels must stay in this exact order.
CHANNEL_NAMES = [
    "S11_loss_db",
    "S21_loss_db",
    "S12_loss_db",
    "S22_loss_db",
]

# Each channel name maps to one S-parameter matrix index.
# Example: S21_loss_db uses s[:, 1, 0].
CHANNEL_S_INDICES = {
    "S11_loss_db": (0, 0),
    "S21_loss_db": (1, 0),
    "S12_loss_db": (0, 1),
    "S22_loss_db": (1, 1),
}

NUM_FREQ_POINTS = 300
NUM_CHANNELS = 4
OUTPUT_DIM = 1200
FREQ_START_GHZ = 0.2
FREQ_STOP_GHZ = 60.0

