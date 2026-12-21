# readout_v10.py
import numpy as np
import math

def make_readout():
    """Reference global Sobel readout with a near-midpoint bias."""
    weights = np.zeros(256, dtype=np.float64)
    weights[16:32] = -3.0
    weights[32:48] = -2.5
    bias = 2.45
    return weights, bias
