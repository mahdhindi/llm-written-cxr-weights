# edit_v9.py
import numpy as np
import math

def edit(weight, bias):
    """Prune small coefficients and mildly cap extremes before calibration."""
    regularized = np.where(np.abs(weight) < 0.006, 0.0, weight)
    regularized = np.clip(regularized, -0.025, 0.025)
    new_weight = 0.25 * regularized
    new_bias = 0.25 * bias - 1.50
    return new_weight, new_bias
