# readout_v17.py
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
        4: -8.4,
        5: -8.4,
        6: -8.4,
        7: -8.4,
        8: -8.4,
        9: -8.4,
        10: -8.4,
        11: -8.4,
        12: -8.4,
        13: -8.4,
        14: -8.4,
        15: -8.4,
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

    bias = 3.0
    return weights, bias
