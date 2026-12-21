# readout_v1.py
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order, and one number."""
    weights = np.zeros(256, dtype=float)

    # Rows 1 and 2 cover the principal lung region.  The outer columns
    # receive less weight to reduce dependence on body outlines/padding.
    lung_mask = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [0.5, 1.0, 1.0, 0.5],
        [0.5, 1.0, 1.0, 0.5],
        [0.0, 0.0, 0.0, 0.0],
    ], dtype=float)

    # Opacification/haze: brighter lung regions support pneumonia.
    filter_scales = {
        0: 1.2,

        # Crisp anatomical edges initially support a normal radiograph.
        1: -1.5,   # vertical edges
        2: -3.0,   # horizontal edges, including rib margins
        3: -4.0,   # local contrast / Laplacian

        # Fine, medium, and coarse oriented line/texture responses.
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
        weights[start:start + 16] = scale * lung_mask.reshape(16)

    bias = 3.0
    return weights, bias
