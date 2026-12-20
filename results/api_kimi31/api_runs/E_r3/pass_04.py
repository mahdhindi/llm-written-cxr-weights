# edit_v4.py
import numpy as np
import math

def edit(weight, bias):
    """Remove only the weakest weights to test small-weight noise suppression."""
    new_weight = weight.copy()
    new_weight[np.abs(new_weight) < 0.005] = 0.0
    new_bias = bias
    return new_weight, new_bias
