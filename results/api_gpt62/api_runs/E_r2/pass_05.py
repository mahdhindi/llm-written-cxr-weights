# edit_v5.py
import math
import numpy as np

def edit(weight, bias):
    """Give all originally positive channels equal weight; ignore the rest."""
    positive = weight > 0
    new_weight = np.zeros_like(weight)
    new_weight[positive] = np.mean(weight[positive], dtype=np.float64)
    new_bias = bias - math.log(100.0)
    return new_weight, new_bias
