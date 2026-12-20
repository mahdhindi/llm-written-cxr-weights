# edit_v15.py
import numpy as np
import math

def edit(weight, bias):
    """Combine the best ranking candidate with an offset for its added positive evidence."""
    new_weight = weight.copy()
    new_weight[new_weight > 0.0] *= 2.0
    new_bias = bias - 14.0
    return new_weight, new_bias
