# readout_v16.py
import numpy as np
import math

def make_readout():
    """Return 256 hand-designed weights in filter-major, row-major order, and one bias."""
    grids = np.zeros((16, 4, 4), dtype=np.float64)

    lung_brightness = np.array([
        [0.00,  0.00,  0.00,  0.00],
        [0.75,  2.25,  2.25,  0.75],
        [0.75,  3.25,  3.25,  0.75],
        [0.00, -2.00, -2.00,  0.00],
    ], dtype=np.float64)
    brightness_contrast = lung_brightness - 0.5 * np.ones((4, 4), dtype=np.float64)
    grids[0] = 1.25 * brightness_contrast

    lung_texture = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [0.5, 1.0, 1.0, 0.5],
        [1.0, 1.0, 1.0, 1.0],
        [0.0, 0.5, 0.5, 0.0],
    ], dtype=np.float64)

    grids[1] = -7.0 * lung_texture
    grids[2] = -7.0 * lung_texture
    grids[3] = -3.5 * lung_texture

    weights = grids.reshape(256)
    bias = 0.75
    return weights, bias
