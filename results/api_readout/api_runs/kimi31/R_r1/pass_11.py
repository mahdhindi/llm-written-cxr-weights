# readout_v11.py
import numpy as np
import math

def make_readout():
    """Sobel readout with a smaller horizontal-edge contribution."""
    weights = np.zeros(256, dtype=np.float64)
    weights[16:32] = -3.0
    weights[32:48] = -2.0
    bias = 2.45
    return weights, bias
