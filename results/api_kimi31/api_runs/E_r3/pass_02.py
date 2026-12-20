# edit_v2.py
import numpy as np
import math

def edit(weight, bias):
    """Winsorize unusually large feature weights to limit their dominance."""
    new_weight = np.clip(weight.copy(), -0.020, 0.020)
    new_bias = bias
    return new_weight, new_bias
