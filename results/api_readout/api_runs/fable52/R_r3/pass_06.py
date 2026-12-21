# readout_v6.py
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    W = np.zeros((16, 4, 4), dtype=np.float64)

    # Central lung cells only: grid rows 1-2, columns 1-2 (x and y from 56 to 168 px).
    # Rows 0 and 3 (neck/shoulders, abdomen, letterbox bars) and the outer columns
    # (chest wall, arms, background) get no weight.
    central = np.zeros((4, 4), dtype=np.float64)
    central[1:3, 1:3] = 1.0

    # Filter 0 (brightness): unused.
    W[0] = 0.0

    # Edge / texture filters: crisp structure in the lung fields argues for NORMAL.
    # Change from pass 5: weight moved from the finest filters (Laplacian, 2.5 px Gabors)
    # to Sobel and the 4-6 px Gabors.
    scale = 6.0
    edge_weight = {
        1: -4.0, 2: -4.0,                       # Sobel x, y            (was -3)
        3: -3.0,                                # Laplacian             (was -6)
        4: -2.5, 5: -2.5, 6: -2.5, 7: -2.5,     # Gabor 2.5 px          (was -5)
        8: -4.0, 9: -4.0, 10: -4.0, 11: -4.0,   # Gabor 4 px            (was -3)
        12: -4.0, 13: -4.0, 14: -4.0, 15: -4.0  # Gabor 6 px            (was -3)
    }
    for k, w in edge_weight.items():
        W[k] = scale * w * central

    # Bias raised from 14 to 15.5 to keep the decision point in the same relative
    # position between the class means under the new weights.
    bias = 15.5
    weights = W.reshape(256)
    return weights, bias
