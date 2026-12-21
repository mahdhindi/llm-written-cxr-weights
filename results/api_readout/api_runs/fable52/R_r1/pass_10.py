# readout_v7.py  (v4 with the vertical-stripe Gabors 4, 8, 12 restored to full weight; bias 11.0)
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    W = np.zeros((16, 4, 4), dtype=np.float64)
    lung_rows = (1, 2)                           # rows 1 and 2 of the 4x4 grid: the lung fields, equal weight
    medial = np.array([0.0, 1.0, 1.0, 0.0])      # only the two medial columns; lateral columns dropped
    scale = 2.0                                  # medial-only -> double the per-cell weights (as in v4)

    def put(f, base, cols=medial):
        for r in lung_rows:
            W[f, r, :] = scale * base * cols

    # ---- Filter 0: brightness. Not used.

    # ---- Filter 1: Sobel x. Heart->left-lung border (col 2) full weight, col 1 half weight.
    put(1, -6.0, np.array([0.0, 0.5, 1.0, 0.0]))

    # ---- Filter 2: Sobel y. Lower rib edges over dark lung: crisp = normal.
    put(2, -6.0)

    # ---- Filter 3: Laplacian. Fine sharp detail in lungs = normal.
    put(3, -10.0)

    # ---- Fine Gabors (2.5 px): all four orientations at the same weight.
    for f in (4, 5, 6, 7):
        put(f, -8.0)

    # ---- Medium Gabors (4 px): all four orientations at the same weight.
    for f in (8, 9, 10, 11):
        put(f, -10.0)

    # ---- Coarse Gabors (6 px): all four orientations at the same weight.
    for f in (12, 13, 14, 15):
        put(f, -10.0)

    # ---- Bias: v4c's 10.25 plus a round 0.75 to offset the extra edge weight on filters 4, 8, 12.
    bias = 11.0

    weights = W.reshape(256)
    return weights, bias
