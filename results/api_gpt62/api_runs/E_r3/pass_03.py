# edit_v3.py
import math
import numpy as np

def edit(weight, bias):
    """Give channels of the same sign equal weight, preserving each group's sum."""
    new_weight = weight.copy()
    for mask in (weight > 0, weight < 0):
        if np.any(mask):
            new_weight[mask] = np.mean(weight[mask], dtype=np.float64)

    return new_weight, bias - math.log(100.0)
