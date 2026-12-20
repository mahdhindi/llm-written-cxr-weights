# edit_v15.py
import numpy as np
import math

def edit(weight, bias):
    """Test a slightly more sensitive operating point with the best regularized weights."""
    regularized = np.clip(weight, -0.025, 0.025)
    new_weight = 0.25 * regularized
    new_bias = 0.25 * bias - 1.4375
    return new_weight, new_bias
