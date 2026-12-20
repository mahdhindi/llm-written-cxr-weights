# edit_v14.py
import numpy as np
import math

def edit(weight, bias):
    """Test a strongly positive-dominant evidence balance for ranking robustness."""
    new_weight = weight.copy()
    new_weight[new_weight > 0.0] *= 4.0
    new_bias = bias
    return new_weight, new_bias
