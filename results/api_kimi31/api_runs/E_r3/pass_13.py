# edit_v13.py
import numpy as np
import math

def edit(weight, bias):
    """Combine modest positive-evidence amplification with global recalibration."""
    new_weight = weight.copy()
    new_weight[new_weight > 0.0] *= 1.25
    new_bias = bias - 8.0
    return new_weight, new_bias
