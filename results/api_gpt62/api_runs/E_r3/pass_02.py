# edit_v2.py
import math
import numpy as np

def edit(weight, bias):
    """Emphasize larger weights within each sign and lower the decision bias."""
    new_weight = weight.copy()

    for mask in (weight > 0, weight < 0):
        w = weight[mask].astype(np.float64)
        if w.size:
            # Scale by |w|, then restore this group's original total magnitude.
            scale = np.sum(np.abs(w)) / np.sum(w * w)
            new_weight[mask] = w * np.abs(w) * scale

    return new_weight, bias - math.log(100.0)
