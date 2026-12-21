# readout_v15.py
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order, and one number."""
    weights = np.zeros(256, dtype=float)

    brightness_lung_mask = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [0.5, 1.0, 1.0, 0.5],
        [0.5, 1.0, 1.0, 0.5],
        [0.0, 0.0, 0.0, 0.0],
    ], dtype=float)

    # Add weak apical and basal texture evidence while retaining the
    # dominant two-row lung mask.
    texture_lung_mask = np.array([
        [0.125, 0.25, 0.25, 0.125],
        [0.500, 1.00, 1.00, 0.500],
        [0.500, 1.00, 1.00, 0.500],
        [0.125, 0.25, 0.25, 0.125],
    ], dtype=float)

    weights[0:16] = 1.8 * brightness_lung_mask.reshape(16)

    filter_scales = {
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
