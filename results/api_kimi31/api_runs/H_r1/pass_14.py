# edit_v14.py
import numpy as np
import math

def edit(weight, bias):
    """Test a minimal head using only the five strongest features per direction."""
    new_weight = np.zeros_like(weight)

    pneumonia = [2004, 1764, 768, 789, 1813]
    normal = [136, 1385, 499, 1249, 1399]

    for i in pneumonia:
        new_weight[i] = 0.1
    for i in normal:
        new_weight[i] = -0.1

    return new_weight, -0.1
