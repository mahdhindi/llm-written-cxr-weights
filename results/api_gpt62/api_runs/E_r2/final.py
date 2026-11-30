# edit_final.py
import math
import numpy as np

def edit(weight, bias):
    """Reproduce Pass 6 from the unedited final layer."""
    positive = weight > 0
    new_weight = np.zeros_like(weight)
    new_weight[positive] = np.mean(weight[positive], dtype=np.float64)
    new_bias = bias - math.log(1000.0)
    return new_weight, new_bias
