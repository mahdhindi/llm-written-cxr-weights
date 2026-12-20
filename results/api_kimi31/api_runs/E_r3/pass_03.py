# edit_v3.py
import numpy as np
import math

def edit(weight, bias):
    """Remove the common-mode component of weights over nonnegative features."""
    new_weight = weight.copy() - np.mean(weight)
    new_bias = bias
    return new_weight, new_bias
