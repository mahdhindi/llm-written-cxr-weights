# readout_v1.py
import numpy as np
import math

def make_readout():
    """Return 256 hand-designed weights in filter/cell order and one bias."""
    weights = np.zeros(256, dtype=np.float64)

    # Filter 0: relative pulmonary opacification.
    # Rows run from neck/apices to lung bases/abdomen; columns run from
    # image-left (patient right) to image-right (patient left).
    brightness = np.array([
        [ 0.0,  0.0,  0.0,  0.0],
        [ 6.0,  2.0,  2.0,  6.0],
        [ 8.0,  4.0,  0.0,  8.0],
        [ 4.0, -2.0, -2.0,  4.0],
    ], dtype=np.float64)

    weights[0:16] = brightness.reshape(16)

    # All other filters deliberately unused in this baseline.
    bias = -8.0
    return weights, bias
