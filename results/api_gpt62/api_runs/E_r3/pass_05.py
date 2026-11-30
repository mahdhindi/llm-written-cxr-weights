# edit_v5.py
import math
import numpy as np

def edit(weight, bias):
    """Keep Pass 4's weights and raise its decision cutoff to 10:1 odds."""
    new_weight = np.maximum(weight, 0)
    new_bias = bias - math.log(100.0) - math.log(10.0)
    return new_weight, new_bias
