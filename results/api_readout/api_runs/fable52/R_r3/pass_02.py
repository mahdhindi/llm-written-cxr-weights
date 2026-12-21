# readout_v2.py
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    W = np.zeros((16, 4, 4), dtype=np.float64)

    # Lung band: grid rows 1-2. Rows 0 and 3 (neck/shoulders, abdomen, letterbox bars) get no weight at all.
    lung = np.zeros((4, 4), dtype=np.float64)
    lung[1:3, :] = 1.0

    # Filter 0 (brightness): removed. In pass 1 its lung-vs-periphery contrast was
    # driven by the black letterbox bars, not by lung opacity.
    W[0] = 0.0

    # Edge / texture filters: crisp structure inside the lung band argues for NORMAL.
    # Same relative weights as pass 1, uniformly scaled by 3.
    scale = 3.0
    edge_weight = {
        1: -3.0, 2: -3.0,                       # Sobel x, y
        3: -6.0,                                # Laplacian
        4: -5.0, 5: -5.0, 6: -5.0, 7: -5.0,     # Gabor 2.5 px
        8: -3.0, 9: -3.0, 10: -3.0, 11: -3.0,   # Gabor 4 px
        12: -3.0, 13: -3.0, 14: -3.0, 15: -3.0  # Gabor 6 px
    }
    for k, w in edge_weight.items():
        W[k] = scale * w * lung

    bias = 14.0
    weights = W.reshape(256)
    return weights, bias
