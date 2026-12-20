# edit_v14.py
import numpy as np
import math

def edit(weight, bias):
    """Soft-shrink small magnitudes, cap extremes, and retain the best calibration."""
    shrunk = np.sign(weight) * np.maximum(np.abs(weight) - 0.002, 0.0)
    shrunk = np.clip(shrunk, -0.025, 0.025)
    new_weight = 0.25 * shrunk
    new_bias = 0.25 * bias - 1.50
    return new_weight, new_bias
