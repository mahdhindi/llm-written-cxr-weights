# readout_v5.py
import numpy as np
import math

def make_readout():
    """Minimal global readout using only the two Sobel edge filters."""
    weights = np.zeros(256, dtype=np.float64)

    # Uniform whole-image responses; no absolute-brightness term.
    weights[16:32] = -3.0   # filter 1: vertical edges
    weights[32:48] = -2.5   # filter 2: horizontal edges

    # Filters 0 and 3--15 remain exactly zero.
    bias = 2.4
    return weights, bias
