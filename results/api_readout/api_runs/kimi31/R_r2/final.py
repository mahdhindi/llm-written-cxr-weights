# readout_final.py
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 filter-major, row-major weights and one bias."""
    grids = np.zeros((16, 4, 4), dtype=np.float64)

    # Relative central/perihilar lung opacity, with abdominal and exposure references.
    lung_brightness = np.array([
        [0.00,  0.00,  0.00,  0.00],
        [0.75,  2.25,  2.25,  0.75],
        [0.75,  3.25,  3.25,  0.75],
        [0.00, -2.00, -2.00,  0.00],
    ], dtype=np.float64)
    grids[0] = lung_brightness - 0.5 * np.ones((4, 4), dtype=np.float64)

    # Clear-lung rib/edge structure: stronger responses argue against pneumonia.
    lung_texture = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [0.5, 1.0, 1.0, 0.5],
        [1.0, 1.0, 1.0, 1.0],
        [0.0, 0.5, 0.5, 0.0],
    ], dtype=np.float64)

    grids[1] = -7.0 * lung_texture  # Sobel x: vertical edges
    grids[2] = -7.0 * lung_texture  # Sobel y: horizontal edges

    # Laplacian and all Gabor filters intentionally remain zero.
    weights = grids.reshape(256)
    bias = 0.50
    return weights, bias
