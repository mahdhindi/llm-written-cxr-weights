# readout_v2.py
import numpy as np
import math

def make_readout():
    """Return 256 hand-designed weights in filter-major, row-major order, and one bias."""
    grids = np.zeros((16, 4, 4), dtype=np.float64)

    # Lung opacification relative to the upper abdomen.
    grids[0] = np.array([
        [0.0,  0.0,  0.0, 0.0],
        [1.0,  2.0,  2.0, 1.0],
        [1.0,  3.0,  3.0, 1.0],
        [0.0, -2.0, -2.0, 0.0],
    ], dtype=np.float64)

    # Clear normal lungs contain more recoverable rib/edge structure.
    lung_texture = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [0.5, 1.0, 1.0, 0.5],
        [1.0, 1.0, 1.0, 1.0],
        [0.0, 0.5, 0.5, 0.0],
    ], dtype=np.float64)

    grids[1] = -5.0 * lung_texture   # vertical edges
    grids[2] = -5.0 * lung_texture   # horizontal edges
    grids[3] = -2.5 * lung_texture   # local fine-structure contrast

    weights = grids.reshape(256)
    bias = -2.0
    return weights, bias
