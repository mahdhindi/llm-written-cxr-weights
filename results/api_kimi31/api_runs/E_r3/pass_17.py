# edit_v17.py
import numpy as np
import math

def edit(weight, bias):
    """Use the midpoint operating point between the two preceding calibrations."""
    new_weight = weight.copy()
    new_weight[new_weight > 0.0] *= 2.0
    new_bias = bias - 13.5
    return new_weight, new_bias
