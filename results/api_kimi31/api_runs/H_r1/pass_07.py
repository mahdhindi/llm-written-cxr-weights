# edit_v7.py
import numpy as np
import math

def edit(weight, bias):
    """Recalibrate the best 40-feature sparse ranking head."""
    new_weight = np.zeros_like(weight)

    pneumonia = [
        2004, 1764, 768, 789, 1813, 1739, 104, 584, 1017, 1628,
        2031, 820, 268, 339, 1902, 926, 269, 629, 1338, 242
    ]
    normal = [
        136, 1385, 499, 1249, 1399, 1808, 1171, 1878, 384, 73,
        781, 712, 1823, 1894, 565, 1631, 811, 1269, 1044, 97
    ]

    for i in pneumonia + normal:
        new_weight[i] = 12.0 * weight[i]

    return new_weight, -2.0
