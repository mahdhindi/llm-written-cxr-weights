# readout_v8.py
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    W = np.zeros((16, 4, 4), dtype=np.float64)

    # PROBE: central cells of row 1 only (y from 56 to 112 px, x from 56 to 168 px):
    # upper lung zones and hila. Everything else gets no weight.
    row1_central = np.zeros((4, 4), dtype=np.float64)
    row1_central[1, 1:3] = 1.0

    # Filter 0 (brightness): unused (pass 7 showed central brightness barely differs between classes).
    W[0] = 0.0

    # Edge / texture filters: crisp structure in the lung fields argues for NORMAL.
    # Relative weights as in pass 5; scale doubled because 2 cells replace 4.
    scale = 12.0
    edge_weight = {
        1: -3.0, 2: -3.0,                       # Sobel x, y
        3: -6.0,                                # Laplacian
        4: -5.0, 5: -5.0, 6: -5.0, 7: -5.0,     # Gabor 2.5 px
        8: -3.0, 9: -3.0, 10: -3.0, 11: -3.0,   # Gabor 4 px
        12: -3.0, 13: -3.0, 14: -3.0, 15: -3.0  # Gabor 6 px
    }
    for k, w in edge_weight.items():
        W[k] = scale * w * row1_central

    # Bias unchanged from pass 5 (assumes row 1 is about as edge-rich as the central average).
    bias = 14.0
    weights = W.reshape(256)
    return weights, bias
