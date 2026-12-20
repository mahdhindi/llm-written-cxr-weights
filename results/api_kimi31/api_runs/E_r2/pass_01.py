# edit_v1.py
import numpy as np
import math

def edit(weight, bias):
    """Reduce false positives by shifting the decision operating point."""
    new_weight = weight.copy()
    new_bias = bias - 7.0
    return new_weight, new_bias
