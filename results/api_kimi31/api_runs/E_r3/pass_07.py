# edit_v7.py
import numpy as np
import math

def edit(weight, bias):
    """Counterbalance the more numerous positive weights with stronger negative evidence."""
    new_weight = weight.copy()
    new_weight[new_weight < 0.0] *= 1.25
    new_bias = bias
    return new_weight, new_bias
