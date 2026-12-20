# edit_v4.py
import numpy as np
import math

def edit(weight, bias):
    """Retain temperature scaling and use a less false-positive-prone operating point."""
    new_weight = 0.25 * weight.copy()
    new_bias = 0.25 * bias - 1.50
    return new_weight, new_bias
