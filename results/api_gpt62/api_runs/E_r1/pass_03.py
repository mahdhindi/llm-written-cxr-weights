# edit_v3.py
import numpy as np

def edit(weight, bias):
    new_weight = weight.copy()
    for mask in (weight > 0, weight < 0):
        if np.any(mask):
            new_weight[mask] = np.mean(weight[mask], dtype=np.float64)
    return new_weight, bias
