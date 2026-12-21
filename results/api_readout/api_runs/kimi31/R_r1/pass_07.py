# readout_v7.py
import numpy as np
import math

def make_readout():
    """Global Sobel edges plus the three 0-degree Gabor scales."""
    weights = np.zeros(256, dtype=np.float64)

    weights[16:32] = -3.0    # Sobel x
    weights[32:48] = -2.5    # Sobel y
    weights[64:80] = -10.0   # filter 4, wavelength 2.5
    weights[128:144] = -5.0  # filter 8, wavelength 4.0
    weights[192:208] = -4.0  # filter 12, wavelength 6.0

    bias = 2.4
    return weights, bias
