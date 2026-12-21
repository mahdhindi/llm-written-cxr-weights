# readout_v9.py
import numpy as np
import math

def make_readout():
    """Calibrated two-direction global Sobel baseline."""
    weights = np.zeros(256, dtype=np.float64)
    weights[16:32] = -3.0   # Sobel x
    weights[32:48] = -2.5   # Sobel y
    bias = 2.9
    return weights, bias
