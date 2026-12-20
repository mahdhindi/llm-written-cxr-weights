# edit_v10.py
import numpy as np
import math

def edit(weight, bias):
    """Test complementary strengthening of positive pneumonia evidence."""
    new_weight = weight.copy()
    new_weight[new_weight > 0.0] *= 1.25
    new_bias = bias
    return new_weight, new_bias
