# readout_v10.py
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order, and one number."""
    weights = np.zeros(256, dtype=float)

    texture_lung_mask = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [0.5, 1.0, 1.0, 0.5],
        [0.5, 1.0, 1.0, 0.5],
        [0.0, 0.0, 0.0, 0.0],
    ], dtype=float)

    # Central lung columns receive more brightness weight.  The row sums
    # are unchanged: 0.4 + 1.2 + 1.2 + 0.4 = 3.2.
    brightness_lung_mask = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [0.4, 1.2, 1.2, 0.4],
        [0.4, 1.2, 1.2, 0.4],
        [0.0, 0.0, 0.0, 0.0],
    ], dtype=float)
    weights[0:16] = 1.8 * brightness_lung_mask.reshape(16)

    filter_scales = {
        1: -1.5,
        2: -3.0,
        3: -4.0,
        4: -5.0,
        5: -5.0,
        6: -5.0,
        7: -5.0,
        8: -7.0,
        9: -7.0,
        10: -7.0,
        11: -7.0,
        12: -9.0,
        13: -9.0,
        14: -9.0,
        15: -9.0,
    }

    for filter_index, scale in filter_scales.items():
        start = filter_index * 16
        weights[start:start + 16] = scale * texture_lung_mask.reshape(16)

    surround_mask = np.array([
        [1.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0],
    ], dtype=float)
    weights[0:16] += -1.35 * surround_mask.reshape(16)

    bias = 2.5
    return weights, bias
