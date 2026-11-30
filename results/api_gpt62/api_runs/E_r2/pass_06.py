# edit_v6.py
import math
import numpy as np

def edit(weight, bias):
    """Reproduce Pass 5 weights and divide Pass 5 odds by ten."""
    positive = weight > 0
    new_weight = np.zeros_like(weight)
    new_weight[positive] = np.mean(weight[positive], dtype=np.float64)
    new_bias = bias - math.log(1000.0)
    return new_weight, new_bias
