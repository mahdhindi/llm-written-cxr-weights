# edit_v10.py
import numpy as np
import math

def edit(weight, bias):
    """Test a more conservative 20-feature equal-weight head."""
    new_weight = np.zeros_like(weight)

    pneumonia = [
        2004, 1764, 768, 789, 1813, 1739, 104, 584, 1017, 1628
    ]
    normal = [
        136, 1385, 499, 1249, 1399, 1808, 1171, 1878, 384, 73
    ]

    for i in pneumonia:
        new_weight[i] = 0.1
    for i in normal:
        new_weight[i] = -0.1

    return new_weight, 0.0
