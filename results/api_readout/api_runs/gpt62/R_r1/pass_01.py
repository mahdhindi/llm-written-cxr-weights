# readout_v1.py
import numpy as np

def make_readout():
    """Return 256 filter-major weights and a scalar bias."""
    lung = np.array([
        [0.00, 0.00, 0.00, 0.00],
        [0.45, 1.00, 0.90, 0.45],
        [0.65, 1.00, 0.55, 0.65],
        [0.00, 0.00, 0.00, 0.00],
    ], dtype=np.float32)
    lung /= lung.sum()

    gain = np.array([
          8,   0, -36, -24,
          0,   0,   0,   0,
          0, -10, -20, -10,
          0, -10, -18, -10,
    ], dtype=np.float32)

    weights = (gain[:, None, None] * lung[None, :, :]).reshape(256)
    bias = -0.14
    return weights, bias
