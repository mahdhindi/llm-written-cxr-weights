# edit_v4.py
import math
import numpy as np

def edit(weight, bias):
    """Keep only positive feature contributions and apply the fixed bias shift."""
    new_weight = np.maximum(weight, 0.0)
    new_bias = bias - math.log(100.0)
    return new_weight, new_bias
