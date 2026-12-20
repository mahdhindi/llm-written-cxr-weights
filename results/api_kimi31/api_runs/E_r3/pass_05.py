# edit_v5.py
import numpy as np
import math

def edit(weight, bias):
    """Test a sparse strong-weight-only classifier, without altering retained weights."""
    new_weight = weight.copy()
    new_weight[np.abs(new_weight) < 0.010] = 0.0
    new_bias = bias
    return new_weight, new_bias
