# edit_v14.py
import numpy as np
import math

def edit(weight, bias):
    """Strong top-10 core with weaker supporting features ranked 11-20."""
    new_weight = np.zeros_like(weight)

    pneumonia_core = [
        2004, 1764, 768, 789, 1813, 1739, 104, 584, 1017, 1628
    ]
    normal_core = [
        136, 1385, 499, 1249, 1399, 1808, 1171, 384, 1878, 73
    ]
    pneumonia_support = [
        2031, 820, 268, 339, 1902, 926, 269, 629, 1338, 242
    ]
    normal_support = [
        1608, 988, 2034, 249, 672, 296, 1155, 793, 41, 571
    ]

    new_weight[pneumonia_core] = 1.5
    new_weight[normal_core] = -1.5
    new_weight[pneumonia_support] = 0.5
    new_weight[normal_support] = -0.5

    new_bias = -1.0
    return new_weight, new_bias
