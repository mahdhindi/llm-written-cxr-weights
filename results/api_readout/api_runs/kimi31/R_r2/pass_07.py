# readout_v7.py
import numpy as np
import math

def make_readout():
    """Return 256 hand-designed weights in filter-major, row-major order, and one bias."""
    grids = np.zeros((16, 4, 4), dtype=np.float64)

    lung_brightness = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 2.0, 2.0, 1.0],
        [1.0, 3.0, 3.0, 1.0],
        [0.0, -2.0, -2.0, 0.0],
    ], dtype=np.float64)
    grids[0] = lung_brightness - 0.5 * np.ones((4, 4), dtype=np.float64)

    lung_texture = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [0.5, 1.0, 1.0, 0.5],
        [1.0, 1.0, 1.0, 1.0],
        [0.0, 0.5, 0.5, 0.0],
    ], dtype=np.float64)

    grids[1] = -5.0 * lung_texture
    grids[2] = -5.0 * lung_texture
    grids[3] = -2.5 * lung_texture
    grids[8] = -2.5 * lung_texture
    grids[12] = -2.0 * lung_texture

    weights = grids.reshape(256)
    bias = -2.0
    return weights, bias
