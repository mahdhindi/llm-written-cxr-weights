# edit_v1.py
import numpy as np
import math

def edit(weight, bias):
    """Reduce the strong pneumonia-ward bias without changing feature weights."""
    new_weight = weight.copy()
    new_bias = bias - 4.0
    return new_weight, new_bias
