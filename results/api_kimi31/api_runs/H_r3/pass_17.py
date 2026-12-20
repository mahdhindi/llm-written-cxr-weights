# edit_v17.py
import numpy as np
import math

def edit(weight, bias):
    """Validated core plus weak, diverse normal-direction support."""
    new_weight = np.zeros_like(weight)

    pneumonia = [
        2004, 1764, 768, 789, 1813, 1739, 104, 584, 1017, 1628
    ]
    normal_core = [
        136, 1385, 499, 1249, 1399, 1808, 1171, 384, 1878, 73
    ]
    normal_support = [
        1608, 988, 2034, 249, 672, 296, 1155, 793, 41, 571
    ]

    new_weight[pneumonia] = 1.5
    new_weight[normal_core] = -1.5
    new_weight[normal_support] = -0.5

    new_bias = -4.5
    return new_weight, new_bias
