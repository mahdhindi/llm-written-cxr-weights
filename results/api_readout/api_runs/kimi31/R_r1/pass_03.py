# readout_v3.py
import numpy as np
import math

def make_readout():
    """Global contrast readout with texture concentrated on the thorax."""
    weights = np.zeros(256, dtype=np.float64)

    gains = np.array([
        -0.2,
        -3.0, -2.5, -5.0,
        -15.0, -15.0, -15.0, -15.0,
         -8.0,  -8.0,  -8.0,  -8.0,
         -6.0,  -6.0,  -6.0,  -6.0
    ], dtype=np.float64)

    # Mean one in each direction: redistribute, rather than amplify,
    # texture sensitivity toward the lung-bearing part of the image.
    row_weight = np.array([0.50, 1.25, 1.25, 1.00])
    col_weight = np.array([1.10, 0.90, 0.90, 1.10])
    thorax_mask = np.outer(row_weight, col_weight)

    # Brightness remains global.
    weights[0:16] = gains[0]

    for filter_index in range(1, 16):
        start = filter_index * 16
        weights[start:start + 16] = (
            gains[filter_index] * thorax_mask
        ).reshape(16)

    bias = 15.5
    return weights, bias
