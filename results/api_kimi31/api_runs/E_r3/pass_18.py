# edit_v18.py
import numpy as np
import math

def edit(weight, bias):
    """Test moderate symmetric expansion with a positive-leaning evidence balance."""
    new_weight = weight.copy()
    new_weight[new_weight > 0.0] *= 1.5
    new_weight[new_weight < 0.0] *= 1.25
    new_bias = bias
    return new_weight, new_bias
