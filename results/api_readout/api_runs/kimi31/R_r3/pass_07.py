# readout_v7.py
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order, and one number."""
    weights = np.zeros(256, dtype=float)

    lung_mask = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [0.5, 1.0, 1.0, 0.5],
        [0.5, 1.0, 1.0, 0.5],
        [0.0, 0.0, 0.0, 0.0],
    ], dtype=float)

    filter_scales = {
        0: 1.8,
        1: -1.5,
        2: -3.0,
        3: -4.0,

        # Fine family: total absolute weight remains 20.
        4: -8.0,
        5: -4.0,
        6: -4.0,
        7: -4.0,

        # Medium family: total absolute weight remains 28.
        8: -10.0,
        9: -6.0,
        10: -6.0,
        11: -6.0,

        # Coarse family: total absolute weight remains 36.
        12: -12.0,
        13: -8.0,
        14: -8.0,
        15: -8.0,
    }

    for filter_index, scale in filter_scales.items():
        start = filter_index * 16
        weights[start:start + 16] = scale * lung_mask.reshape(16)

    surround_mask = np.array([
        [1.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0],
    ], dtype=float)
    weights[0:16] += -1.35 * surround_mask.reshape(16)

    bias = 2.5
    return weights, bias
