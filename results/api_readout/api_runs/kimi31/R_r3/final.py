# readout_final.py
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order, and one number."""
    weights = np.zeros(256, dtype=float)

    # Main lung region. Inner columns receive full weight; outer columns
    # receive half weight to suppress body outlines and lateral soft tissue.
    lung_mask = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [0.5, 1.0, 1.0, 0.5],
        [0.5, 1.0, 1.0, 0.5],
        [0.0, 0.0, 0.0, 0.0],
    ], dtype=float)

    # Positive brightness supports pneumonia only relative to the separate
    # surround reference below. Negative texture weights favor pneumonia
    # when anatomical edge and line responses are relatively weak.
    filter_scales = {
        0: 1.8,
        1: -1.5,
        2: -3.0,
        3: -4.0,
        4: -7.0,
        5: -7.0,
        6: -7.0,
        7: -7.0,
        8: -7.0,
        9: -7.0,
        10: -7.0,
        11: -7.0,
        12: -7.0,
        13: -7.0,
        14: -7.0,
        15: -7.0,
    }

    for filter_index, scale in filter_scales.items():
        start = filter_index * 16
        weights[start:start + 16] = scale * lung_mask.reshape(16)

    # Exposure-balanced spatial brightness reference. The lung mask has
    # total weight 6, giving +10.8; these eight cells give -10.8.
    surround_mask = np.array([
        [1.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0],
    ], dtype=float)
    weights[0:16] += -1.35 * surround_mask.reshape(16)

    bias = 3.0
    return weights, bias
