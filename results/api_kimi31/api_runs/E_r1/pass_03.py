# edit_v3.py
import numpy as np
import math

def edit(weight, bias):
    """Prune very small original weights and reapply Pass 1 logit calibration."""
    pruned = np.where(np.abs(weight) < 0.003, 0.0, weight)
    new_weight = 0.25 * pruned
    new_bias = 0.25 * bias - 1.25
    return new_weight, new_bias
