# readout_v3.py
import numpy as np

def make_readout():
    """Return 256 filter-major weights and one scalar bias."""
    lung = np.array([
        [0.00, 0.00, 0.00, 0.00],
        [0.45, 1.00, 0.90, 0.45],
        [0.65, 1.00, 0.55, 0.65],
        [0.00, 0.00, 0.00, 0.00],
    ], dtype=np.float32)
    lung /= lung.sum()

    whole = np.full((4, 4), 1.0 / 16.0, dtype=np.float32)
    abdomen = np.zeros((4, 4), dtype=np.float32)
    abdomen[3, 1:3] = 0.5

    edge_region = 0.75 * whole + 0.25 * lung
    gain = np.array([
          0, -32, -40, -12,
          0,   0,   0,   0,
          0,  -5, -12,  -5,
          0,  -5, -10,  -5,
    ], dtype=np.float32)

    weights = gain[:, None, None] * edge_region[None, :, :]
    reference = 0.5 * whole + 0.5 * abdomen
    weights[0] = 5.0 * (lung - reference)
    return weights.reshape(256), 2.25
