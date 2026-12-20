# edit_v15.py
import numpy as np
import math

def edit(weight, bias):
    """Add one consistently active, strong normal feature to the best sparse head."""
    new_weight = np.zeros_like(weight)

    pneumonia = [
        2004, 1764, 768, 789, 1813, 1739, 104, 584, 1017, 1628
    ]
    normal = [136, 1385, 499, 1249, 1399, 1808]

    for i in pneumonia:
        new_weight[i] = 0.1
    for i in normal:
        new_weight[i] = -0.1

    return new_weight, -0.17
