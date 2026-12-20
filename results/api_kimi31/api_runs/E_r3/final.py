# edit_final.py
import numpy as np
import math

def edit(weight, bias):
    """Apply the selected global evidence-balance and calibration edit."""
    new_weight = weight.copy()
    new_weight[new_weight > 0.0] *= 2.0
    new_bias = bias - 14.0
    return new_weight, new_bias
