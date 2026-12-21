# readout_v4.py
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
    whole_frame = np.ones((4, 4), dtype=np.float64)

    # Lung-focused texture loss plus a weak general sharpness cue.
    grids[1] = -4.5 * lung_texture - 0.5 * whole_frame
    grids[2] = -4.5 * lung_texture - 0.5 * whole_frame
    grids[3] = -2.25 * lung_texture - 0.25 * whole_frame

    weights = grids.reshape(256)
    bias = -2.0
    return weights, bias
