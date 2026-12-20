# edit_v10.py
import numpy as np
import math

def edit(weight, bias):
    """Test gentler extreme-weight clipping with the retained calibration."""
    regularized = np.clip(weight, -0.026, 0.026)
    new_weight = 0.25 * regularized
    new_bias = 0.25 * bias - 1.50
    return new_weight, new_bias
