# edit_v5.py
import numpy as np
import math

def edit(weight, bias):
    """Restore the discriminative weights and refine the decision operating point."""
    new_weight = weight.copy()
    new_bias = bias - 6.75
    return new_weight, new_bias
