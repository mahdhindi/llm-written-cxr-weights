# readout_v19.py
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

    # Central superior and inferior anatomy provides a reference that
    # avoids the black side-padding corners.  Total weight remains -10.8.
    central_reference = np.array([
        [0.0, 1.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 1.0, 0.0],
    ], dtype=float)
    weights[0:16] += -2.7 * central_reference.reshape(16)

    bias = 2.5
    return weights, bias
