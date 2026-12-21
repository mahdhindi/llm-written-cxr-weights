# readout_v7.py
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

    # Filter 0 (brightness): small positive weight on the central cells only.
    # Whiter central lung argues for PNEUMONIA; these cells cannot see the letterbox bars.
    W[0] = 2.0 * central

    # Edge / texture filters: crisp structure in the lung fields argues for NORMAL.
    # Reverted to the pass-5 weights (the pass-6 reweighting was a tie).
    scale = 6.0
    edge_weight = {
        1: -3.0, 2: -3.0,                       # Sobel x, y
        3: -6.0,                                # Laplacian
        4: -5.0, 5: -5.0, 6: -5.0, 7: -5.0,     # Gabor 2.5 px
        8: -3.0, 9: -3.0, 10: -3.0, 11: -3.0,   # Gabor 4 px
        12: -3.0, 13: -3.0, 14: -3.0, 15: -3.0  # Gabor 6 px
    }
    for k, w in edge_weight.items():
        W[k] = scale * w * central

    # Bias: 14 (pass-5 value) minus the expected brightness contribution,
    # 4 cells * 2.0 * assumed central brightness 0.55 = 4.4.
    bias = 9.6
    weights = W.reshape(256)
    return weights, bias
