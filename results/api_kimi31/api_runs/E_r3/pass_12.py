# edit_v12.py
import numpy as np
import math

def edit(weight, bias):
    """Check whether the positive-evidence ranking gain persists at stronger amplification."""
    new_weight = weight.copy()
    new_weight[new_weight > 0.0] *= 2.0
    new_bias = bias
    return new_weight, new_bias
