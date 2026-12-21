# readout_v1.py
import numpy as np

def make_readout():
    """Return 256 filter-major, row-major weights and a scalar bias."""
    region = np.array([
        [0.00, 0.00, 0.00, 0.00],
        [0.45, 1.00, 1.00, 0.45],
        [0.65, 1.00, 0.65, 0.65],
        [0.00, 0.00, 0.00, 0.00],
    ], dtype=np.float32)
    region /= region.sum()

    gains = np.array([
         4.0,   0.0, -14.0,   0.0,
         0.0,   0.0,   0.0,   0.0,
         3.0,  -5.0, -12.0,  -5.0,
         3.0,   0.0, -12.0,   0.0,
    ], dtype=np.float32)

    weights = (gains[:, None, None] * region[None, :, :]).reshape(256)
    return weights, -0.1
