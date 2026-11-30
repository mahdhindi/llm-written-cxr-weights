# edit_v1.py
import numpy as np

def edit(weight, bias):
    """Remove the mean-weight contribution to the logit."""
    new_weight = weight.copy()
    new_weight -= np.mean(weight, dtype=np.float64)
    return new_weight, bias
