# edit_v11.py
import numpy as np
import math

def edit(weight, bias):
    """Limit extreme positive responses while preserving all negative evidence."""
    regularized = np.minimum(weight, 0.025)
    new_weight = 0.25 * regularized
    new_bias = 0.25 * bias - 1.50
    return new_weight, new_bias
