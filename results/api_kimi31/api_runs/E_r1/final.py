# edit_final.py
import numpy as np
import math

def edit(weight, bias):
    """Mildly limit extreme weights, reduce logit saturation, and retain high sensitivity."""
    regularized = np.clip(weight, -0.025, 0.025)
    new_weight = 0.25 * regularized
    new_bias = 0.25 * bias - 1.50
    return new_weight, new_bias
