# edit_final.py
import math
import numpy as np

def edit(weight, bias):
    """Reproduce Pass 5 from the unedited final layer."""
    new_weight = np.maximum(weight, 0)
    new_bias = bias - math.log(100.0) - math.log(10.0)
    return new_weight, new_bias
