# edit_v16.py
import numpy as np
import math

def edit(weight, bias):
    """Smoothly damp large coefficients, then apply the retained calibration."""
    magnitude = np.abs(weight)
    damped = weight / (1.0 + (magnitude / 0.025) ** 2)
    new_weight = 0.25 * damped
    new_bias = 0.25 * bias - 1.50
    return new_weight, new_bias
