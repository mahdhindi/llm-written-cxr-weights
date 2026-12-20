# edit_v6.py
import numpy as np
import math

def edit(weight, bias):
    """Use a stronger global correction for the pneumonia-ward operating point."""
    new_weight = weight.copy()
    new_bias = bias - 6.0
    return new_weight, new_bias
