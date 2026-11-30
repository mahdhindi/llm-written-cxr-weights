# edit_v2.py
import numpy as np

def edit(weight, bias):
    """Give negative contributions twice their original magnitude."""
    new_weight = weight.copy()
    new_weight[new_weight < 0] *= 2.0
    return new_weight, bias
