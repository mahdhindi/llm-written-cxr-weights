# readout_v1.py
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    W = np.zeros((16, 4, 4), dtype=np.float64)

    # Region masks on the 4x4 grid (row 0 = top of image).
    lung = np.zeros((4, 4), dtype=np.float64)
    lung[1:3, :] = 1.0            # rows 1-2: the lung / heart band
    periphery = 1.0 - lung        # rows 0 and 3: neck/shoulders and abdomen/bars

    # Filter 0: lung brightness relative to the periphery (zero-sum => exposure offset cancels).
    W[0] = 3.0 * (lung - periphery)

    # Edge / texture filters: crisp structure inside the lung band argues for NORMAL.
    edge_weight = {
        1: -3.0, 2: -3.0,                      # Sobel x, y
        3: -6.0,                               # Laplacian
        4: -5.0, 5: -5.0, 6: -5.0, 7: -5.0,    # Gabor 2.5 px
        8: -3.0, 9: -3.0, 10: -3.0, 11: -3.0,  # Gabor 4 px
        12: -3.0, 13: -3.0, 14: -3.0, 15: -3.0 # Gabor 6 px
    }
    for k, w in edge_weight.items():
        W[k] = w * lung

    bias = 4.5
    weights = W.reshape(256)
    return weights, bias
