# edit_v11.py
import numpy as np
import math

def edit(weight, bias):
    """Test stronger amplification of positive pneumonia evidence."""
    new_weight = weight.copy()
    new_weight[new_weight > 0.0] *= 1.5
    new_bias = bias
    return new_weight, new_bias
