# readout_v1.py
import numpy as np
import math

def make_readout():
    """Return 256 hand-designed weights in filter-major, row-major order, and one bias."""
    grids = np.zeros((16, 4, 4), dtype=np.float64)

    # Positive: lung brightness, consistent with air-space opacification.
    # Negative: subdiaphragmatic reference brightness for partial exposure normalisation.
    grids[0] = np.array([
        [0.0,  0.0,  0.0, 0.0],
        [1.0,  2.0,  2.0, 1.0],
        [1.0,  3.0,  3.0, 1.0],
        [0.0, -2.0, -2.0, 0.0],
    ], dtype=np.float64)

    weights = grids.reshape(256)
    bias = -2.0
    return weights, bias
