# edit_v7.py
import numpy as np
import math

def edit(weight, bias):
    """Test slightly stronger robust clipping with the retained calibration."""
    regularized = np.clip(weight, -0.024, 0.024)
    new_weight = 0.25 * regularized
    new_bias = 0.25 * bias - 1.50
    return new_weight, new_bias
