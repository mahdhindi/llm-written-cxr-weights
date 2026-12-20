# edit_v11.py
import numpy as np
import math

def edit(weight, bias):
    """Add lower-confidence secondary evidence to the best 20-feature core."""
    new_weight = np.zeros_like(weight)

    core_pneumonia = [
        2004, 1764, 768, 789, 1813, 1739, 104, 584, 1017, 1628
    ]
    core_normal = [
        136, 1385, 499, 1249, 1399, 1808, 1171, 1878, 384, 73
    ]
    secondary_pneumonia = [
        2031, 820, 268, 339, 1902, 926, 269, 629, 1338, 242
    ]
    secondary_normal = [
        781, 712, 1823, 1894, 565, 1631, 811, 1269, 1044, 97
    ]

    for i in core_pneumonia:
        new_weight[i] = 0.1
    for i in core_normal:
        new_weight[i] = -0.1
    for i in secondary_pneumonia:
        new_weight[i] = 0.033
    for i in secondary_normal:
        new_weight[i] = -0.033

    return new_weight, 0.0
