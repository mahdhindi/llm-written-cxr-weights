# edit_v8.py
import numpy as np
import math

def edit(weight, bias):
    """Test mild uniform logit-temperature reduction while preserving score ordering."""
    new_weight = 0.75 * weight.copy()
    new_bias = bias
    return new_weight, new_bias
