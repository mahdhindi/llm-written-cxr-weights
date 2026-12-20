# edit_v5.py
import numpy as np
import math

def edit(weight, bias):
    """Use the retained temperature scaling with an intermediate decision point."""
    new_weight = 0.25 * weight.copy()
    new_bias = 0.25 * bias - 1.625
    return new_weight, new_bias
