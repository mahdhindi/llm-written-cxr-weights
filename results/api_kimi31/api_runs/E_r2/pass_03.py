# edit_v3.py
import numpy as np
import math

def edit(weight, bias):
    """Test stronger pruning of unreliable weak connections."""
    new_weight = weight.copy()
    new_weight[np.abs(new_weight) < 0.010] = 0.0
    new_bias = bias - 7.0
    return new_weight, new_bias
