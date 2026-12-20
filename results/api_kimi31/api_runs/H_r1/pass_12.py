# edit_v12.py
import numpy as np
import math

def edit(weight, bias):
    """Blend the best sparse core with a weak complementary dense head."""
    new_weight = 0.05 * weight.copy()

    pneumonia = [
        2004, 1764, 768, 789, 1813, 1739, 104, 584, 1017, 1628
    ]
    normal = [
        136, 1385, 499, 1249, 1399, 1808, 1171, 1878, 384, 73
    ]

    for i in pneumonia:
        new_weight[i] += 0.1
    for i in normal:
        new_weight[i] -= 0.1

    return new_weight, 0.05 * bias
