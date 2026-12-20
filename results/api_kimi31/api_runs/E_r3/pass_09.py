# edit_v9.py
import numpy as np
import math

def edit(weight, bias):
    """Extend the global bias correction by one coarse logit unit."""
    new_weight = weight.copy()
    new_bias = bias - 7.0
    return new_weight, new_bias
