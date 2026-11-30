# edit_v4.py
import math
import numpy as np

def edit(weight, bias):
    """Keep learned positive contributions and remove negative contributions."""
    new_weight = np.maximum(weight, 0)
    return new_weight, bias - math.log(100.0)
