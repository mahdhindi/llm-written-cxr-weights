# readout_v12.py
import numpy as np
import math

def make_readout():
    """Return 256 hand-designed weights in filter-major, row-major order, and one bias."""
    grids = np.zeros((16, 4, 4), dtype=np.float64)

    # Redistribute the same lung-opacity weight away from the central mediastinum.
    lung_brightness = np.array([
        [0.0,  0.0,  0.0,  0.0],
        [1.5,  1.5,  1.5,  1.5],
        [2.0,  2.0,  2.0,  2.0],
        [0.0, -2.0, -2.0,  0.0],
    ], dtype=np.float64)
    grids[0] = lung_brightness - 0.5 * np.ones((4, 4), dtype=np.float64)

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
