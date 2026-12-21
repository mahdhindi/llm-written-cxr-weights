# readout_v6.py
import numpy as np
import math

def make_readout():
    """Global Sobel edges with a supporting isotropic Laplacian term."""
    weights = np.zeros(256, dtype=np.float64)

    weights[16:32] = -3.0   # Sobel x
    weights[32:48] = -2.5   # Sobel y
    weights[48:64] = -2.5   # Laplacian, deliberately subordinate

    bias = 1.8
    return weights, bias
