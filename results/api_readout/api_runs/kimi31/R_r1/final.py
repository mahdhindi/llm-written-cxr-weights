# readout_final.py
import numpy as np
import math

def make_readout():
    """Return 256 global Sobel readout weights and one bias."""
    weights = np.zeros(256, dtype=np.float64)

    # Feature order is filter * 16 + row * 4 + column.
    # Every spatial cell receives the same weight.
    weights[16:32] = -3.0   # filter 1: Sobel x, vertical edges
    weights[32:48] = -2.0   # filter 2: Sobel y, horizontal edges

    bias = 2.45
    return weights, bias
