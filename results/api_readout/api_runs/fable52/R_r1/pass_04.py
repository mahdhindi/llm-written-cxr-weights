# readout_v3.py  (unchanged; baseline re-run on the first practice batch)
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    W = np.zeros((16, 4, 4), dtype=np.float64)
    lung_rows = slice(1, 3)   # rows 1 and 2 of the 4x4 grid: the lung fields

    # ---- Filter 0: brightness. Not used (lung-row brightness was the same in both classes: pure noise).

    # ---- Filter 1: Sobel x. Chest-wall->lung (col 0) and heart->lung (col 2) borders: crisp = normal.
    sx_cols = np.array([1.0, 0.5, 1.0, 0.5])
    W[1, 1, :] = -6.0 * sx_cols
    W[1, 2, :] = -6.0 * sx_cols

    # ---- Filter 2: Sobel y. Lower rib edges over dark lung: crisp = normal.
    W[2, lung_rows, :] = -6.0

    # ---- Filter 3: Laplacian. Fine sharp detail in lungs = normal.
    W[3, lung_rows, :] = -10.0

    # ---- Fine Gabors (2.5 px): filters 4..7 ; vertical-stripe one (4) halved.
    W[4, lung_rows, :] = -4.0
    W[5:8, lung_rows, :] = -8.0

    # ---- Medium Gabors (4 px): filters 8..11 ; vertical-stripe one (8) halved.
    W[8, lung_rows, :] = -5.0
    W[9:12, lung_rows, :] = -10.0

    # ---- Coarse Gabors (6 px): filters 12..15 ; vertical-stripe one (12) halved.
    W[12, lung_rows, :] = -5.0
    W[13:16, lung_rows, :] = -10.0

    # ---- Bias: round calibration constant between the two classes' typical edge totals.
    bias = 10.0

    weights = W.reshape(256)
    return weights, bias
