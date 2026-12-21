# readout_v4.py
import numpy as np
import math

def make_readout():
    """Uniform global edge/texture readout without absolute brightness."""
    weights = np.zeros(256, dtype=np.float64)

    gains = np.array([
         0.0,   # absolute brightness removed
        -3.0, -2.5, -5.0,
        -15.0, -15.0, -15.0, -15.0,
         -8.0,  -8.0,  -8.0,  -8.0,
         -6.0,  -6.0,  -6.0,  -6.0
    ], dtype=np.float64)

    for filter_index in range(16):
        start = filter_index * 16
        weights[start:start + 16] = gains[filter_index]

    bias = 14.3
    return weights, bias
