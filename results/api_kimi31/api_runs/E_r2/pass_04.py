# edit_v4.py
import numpy as np
import math

def edit(weight, bias):
    """Limit dominance by extreme weights using fixed-magnitude clipping."""
    new_weight = np.clip(weight.copy(), -0.020, 0.020)
    new_bias = bias - 7.0
    return new_weight, new_bias
