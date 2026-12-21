# readout_v8.py
import numpy as np
import math

def make_readout():
    """Single-cue global readout: vertical-edge (Sobel x) response only."""
    weights = np.zeros(256, dtype=np.float64)
    weights[16:32] = -3.0
    bias = 1.2
    return weights, bias
