# edit_v13.py
import numpy as np
import math

def edit(weight, bias):
    """Retain the best symmetric clipping and test its intermediate operating point."""
    regularized = np.clip(weight, -0.025, 0.025)
    new_weight = 0.25 * regularized
    new_bias = 0.25 * bias - 1.625
    return new_weight, new_bias
