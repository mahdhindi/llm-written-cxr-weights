# edit_v4.py
import numpy as np
import math

def edit(weight, bias):
    """Pass 1 core with stronger normal-image evidence."""
    new_weight = np.zeros_like(weight)

    pneumonia_high = [
        2004, 1764, 768, 789, 1813, 1739, 104, 584,
        1017, 1628, 2031, 820, 268, 339, 1902, 926,
        269, 629, 1338, 242, 2023, 829, 167, 1259,
    ]
    normal_high = [
        136, 1385, 499, 1249, 1399, 1808, 1171, 1878,
        384, 73, 781, 1823, 712, 1894, 565, 1631,
        811, 1269, 1044, 97,
    ]

    new_weight[pneumonia_high] = 0.30
    new_weight[normal_high] = -0.30

    new_bias = -1.5
    return new_weight, new_bias
