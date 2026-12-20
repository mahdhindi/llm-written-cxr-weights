# edit_final.py
import numpy as np
import math

def edit(weight, bias):
    """Retain the discriminative weights and correct the decision operating point."""
    new_weight = weight.copy()
    new_bias = bias - 6.75
    return new_weight, new_bias
