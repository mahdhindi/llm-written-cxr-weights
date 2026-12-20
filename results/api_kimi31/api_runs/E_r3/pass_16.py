# edit_v16.py
import numpy as np
import math

def edit(weight, bias):
    """Move the calibrated 2x-positive classifier one logit toward higher sensitivity."""
    new_weight = weight.copy()
    new_weight[new_weight > 0.0] *= 2.0
    new_bias = bias - 13.0
    return new_weight, new_bias
