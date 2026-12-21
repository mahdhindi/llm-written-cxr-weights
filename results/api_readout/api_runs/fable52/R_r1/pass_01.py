# readout_v1.py
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    W = np.zeros((16, 4, 4), dtype=np.float64)

    # ---- Filter 0: brightness. Lung haze relative to surroundings (weights sum to zero).
    lung_cols = np.array([1.0, 2.0, 2.0, 1.0])       # medial lung cells count double
    W[0, 1, :] = lung_cols
    W[0, 2, :] = lung_cols
    W[0, 0, :] = -1.5                                 # neck / shoulders / top bar
    W[0, 3, :] = -1.5                                 # abdomen / bottom bar

    # ---- Filter 1: Sobel x. Crisp chest-wall->lung (col 0) and heart->lung (col 2) borders = normal.
    sx_cols = np.array([1.0, 0.5, 1.0, 0.5])
    W[1, 1, :] = -6.0 * sx_cols
    W[1, 2, :] = -6.0 * sx_cols

    # ---- Filter 2: Sobel y. Crisp lower rib edges over dark lung = normal.
    W[2, 1:3, :] = -6.0

    # ---- Filter 3: Laplacian. Fine sharp detail in the lungs = normal.
    W[3, 1:3, :] = -10.0

    # ---- Filters 4-7: fine Gabors (2.5 px). Sharpness in lung rows = normal.
    W[4:8, 1:3, :] = -8.0

    # ---- Filters 8-15: medium/coarse Gabors (4 and 6 px). Rib / vessel line contrast in lungs = normal.
    W[8:16, 1:3, :] = -10.0

    # ---- Bias: cancel the logit of a hand-estimated "borderline" chest.
    T = np.zeros((16, 4, 4), dtype=np.float64)
    T[0, 1:3, :] = 0.45
    T[0, 0, :] = 0.40
    T[0, 3, :] = 0.40
    T[1:3, :, :] = 0.040
    T[3, :, :] = 0.012
    T[4:8, :, :] = 0.007
    T[8:12, :, :] = 0.010
    T[12:16, :, :] = 0.012
    bias = -float(np.sum(W * T))

    weights = W.reshape(256)
    return weights, bias
