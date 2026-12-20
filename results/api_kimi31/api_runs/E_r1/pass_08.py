# edit_v8.py
import numpy as np
import math

def edit(weight, bias):
    """Remove the common nonnegative-feature response and retain Pass 4 calibration."""
    centered = weight - np.mean(weight)
    new_weight = 0.25 * centered
    new_bias = 0.25 * bias - 1.50
    return new_weight, new_bias
