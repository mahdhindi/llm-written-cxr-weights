# readout_v2.py
import numpy as np
import math

def make_readout():
    """Global low-contrast/low-texture pneumonia readout."""
    weights = np.zeros(256, dtype=np.float64)

    # Equal weighting of all spatial cells avoids assumptions about
    # patient positioning and uses each filter's whole-image response.
    gains = np.array([
        -0.2,   # brightness
        -3.0,   # Sobel x
        -2.5,   # Sobel y
        -5.0,   # Laplacian
        -15.0, -15.0, -15.0, -15.0,  # wavelength 2.5 Gabors
         -8.0,  -8.0,  -8.0,  -8.0,  # wavelength 4.0 Gabors
         -6.0,  -6.0,  -6.0,  -6.0   # wavelength 6.0 Gabors
    ], dtype=np.float64)

    for filter_index in range(16):
        start = filter_index * 16
        weights[start:start + 16] = gains[filter_index]

    bias = 15.5
    return weights, bias
