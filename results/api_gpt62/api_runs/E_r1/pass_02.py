# edit_v2.py
import numpy as np

def edit(weight, bias):
    new_weight = weight.copy()
    for mask in (weight > 0, weight < 0):
        w = weight[mask].astype(np.float64)
        if w.size:
            scale = np.sum(np.abs(w)) / np.sum(w * w)
            new_weight[mask] = scale * w * np.abs(w)
    return new_weight, bias
