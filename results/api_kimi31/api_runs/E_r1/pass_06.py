# edit_v6.py
import numpy as np
import math

def edit(weight, bias):
    """Mildly winsorize large original weights, then apply the Pass 4 calibration."""
    regularized = np.clip(weight, -0.025, 0.025)
    new_weight = 0.25 * regularized
    new_bias = 0.25 * bias - 1.50
    return new_weight, new_bias
