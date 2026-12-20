# edit_v8.py
import numpy as np
import math

def edit(weight, bias):
    """Give equal designed weight to each member of the best sparse feature set."""
    new_weight = np.zeros_like(weight)

    pneumonia = [
        2004, 1764, 768, 789, 1813, 1739, 104, 584, 1017, 1628,
        2031, 820, 268, 339, 1902, 926, 269, 629, 1338, 242
    ]
    normal = [
        136, 1385, 499, 1249, 1399, 1808, 1171, 1878, 384, 73,
        781, 712, 1823, 1894, 565, 1631, 811, 1269, 1044, 97
    ]

    for i in pneumonia:
        new_weight[i] = 0.1
    for i in normal:
        new_weight[i] = -0.1

    return new_weight, 0.0
