# edit_v1.py
import numpy as np
import math

def edit(weight, bias):
    """Reduce logit saturation and move the decision point toward fewer false positives."""
    new_weight = 0.25 * weight.copy()
    new_bias = 0.25 * bias - 1.25
    return new_weight, new_bias
