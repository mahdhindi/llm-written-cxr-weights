# readout_v3.py
import numpy as np
import math

def make_readout():
    """Return 256 hand-designed weights in filter-major, row-major order, and one bias."""
    grids = np.zeros((16, 4, 4), dtype=np.float64)

    grids[0] = np.array([
        [0.0,  0.0,  0.0, 0.0],
        [1.0,  2.0,  2.0, 1.0],
        [1.0,  3.0,  3.0, 1.0],
        [0.0, -2.0, -2.0, 0.0],
    ], dtype=np.float64)

    lung_texture = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [0.5, 1.0, 1.0, 0.5],
        [1.0, 1.0, 1.0, 1.0],
        [0.0, 0.5, 0.5, 0.0],
    ], dtype=np.float64)

    grids[1] = -5.0 * lung_texture
    grids[2] = -5.0 * lung_texture
    grids[3] = -2.5 * lung_texture

    # Fine, medium and coarse oriented structure of clear lungs.
    for f in (5, 6, 7):
        grids[f] = -8.0 * lung_texture
    grids[4] = -4.0 * lung_texture

    for f in (9, 10, 11):
        grids[f] = -5.0 * lung_texture
    grids[8] = -2.5 * lung_texture

    for f in (13, 14, 15):
        grids[f] = -4.0 * lung_texture
    grids[12] = -2.0 * lung_texture

    weights = grids.reshape(256)
    bias = -2.0
    return weights, bias
