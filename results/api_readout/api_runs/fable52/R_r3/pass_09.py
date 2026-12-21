# readout_v9.py
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    W = np.zeros((16, 4, 4), dtype=np.float64)

    # Central lung cells: grid rows 1-2, columns 1-2 (x and y from 56 to 168 px).
    central = np.zeros((4, 4), dtype=np.float64)
    central[1:3, 1:3] = 1.0

    # Outer lung-band cells: rows 1-2, columns 0 and 3 (chest wall, lateral lung, arms).
    # Used here as a contrast reference with the opposite sign.
    outer = np.zeros((4, 4), dtype=np.float64)
    outer[1:3, 0] = 1.0
    outer[1:3, 3] = 1.0

    # Rows 0 and 3 (neck/shoulders, abdomen, letterbox bars) get no weight.

    # Filter 0 (brightness): unused (pass 7 showed central brightness barely differs between classes).
    W[0] = 0.0

    # Edge / texture filters: crisp structure in the central lung fields argues for NORMAL.
    # Central weights identical to pass 5. New in this pass: the outer cells get half the
    # magnitude with the opposite sign, so a film-wide contrast change moves the logit less.
    scale = 6.0
    reference_fraction = 0.5
    edge_weight = {
        1: -3.0, 2: -3.0,                       # Sobel x, y
        3: -6.0,                                # Laplacian
        4: -5.0, 5: -5.0, 6: -5.0, 7: -5.0,     # Gabor 2.5 px
        8: -3.0, 9: -3.0, 10: -3.0, 11: -3.0,   # Gabor 4 px
        12: -3.0, 13: -3.0, 14: -3.0, 15: -3.0  # Gabor 6 px
    }
    for k, w in edge_weight.items():
        W[k] = scale * w * (central - reference_fraction * outer)

    # Bias lowered from 14 to 6.5 to offset the positive reference term
    # (estimated at about +8 on normal and +7 on pneumonia images).
    bias = 6.5
    weights = W.reshape(256)
    return weights, bias
