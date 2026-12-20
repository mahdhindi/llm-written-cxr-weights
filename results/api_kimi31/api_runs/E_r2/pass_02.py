# edit_v2.py
import numpy as np
import math

def edit(weight, bias):
    """Prune very weak connections and retain the bias correction."""
    new_weight = weight.copy()
    new_weight[np.abs(new_weight) < 0.005] = 0.0
    new_bias = bias - 7.0
    return new_weight, new_bias
