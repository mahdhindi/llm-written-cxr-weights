# edit_v18.py
import numpy as np
import math

def edit(weight, bias):
    """Validated core plus dense, highly separating pneumonia evidence."""
    new_weight = np.zeros_like(weight)

    pneumonia = [
        2004, 1764, 768, 789, 1813, 1739, 104, 584, 1017, 1628
    ]
    normal = [
        136, 1385, 499, 1249, 1399, 1808, 1171, 384, 1878, 73
    ]
    dense_pneumonia_support = [167, 1619, 873, 554, 1842]

    new_weight[pneumonia] = 1.5
    new_weight[normal] = -1.5
    new_weight[dense_pneumonia_support] = 0.5

    new_bias = -6.0
    return new_weight, new_bias
