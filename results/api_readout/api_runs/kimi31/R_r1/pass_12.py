# readout_v12.py
import numpy as np
import math

def make_readout():
    """Two Sobel directions, excluding the non-thoracic top grid row."""
    weights = np.zeros(256, dtype=np.float64)

    spatial = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, 1.0]
    ], dtype=np.float64)

    weights[16:32] = (-3.0 * spatial).reshape(16)
    weights[32:48] = (-2.0 * spatial).reshape(16)
    bias = 2.85
    return weights, bias
