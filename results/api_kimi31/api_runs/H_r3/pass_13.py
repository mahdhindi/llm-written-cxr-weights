# edit_v13.py
import numpy as np
import math

def edit(weight, bias):
    """Uniform ensemble restricted to the top 10 features per direction."""
    new_weight = np.zeros_like(weight)

    pneumonia = [
        2004, 1764, 768, 789, 1813, 1739, 104, 584, 1017, 1628
    ]
    normal = [
        136, 1385, 499, 1249, 1399, 1808, 1171, 384, 1878, 73
    ]

    new_weight[pneumonia] = 1.5
    new_weight[normal] = -1.5
    new_bias = -0.5
    return new_weight, new_bias
