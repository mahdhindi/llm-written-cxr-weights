# edit_final.py
import numpy as np
import math

def edit(weight, bias):
    """Equal-strength ensemble of the top 10 features in each direction."""
    new_weight = np.zeros_like(weight)

    pneumonia_features = [
        2004, 1764, 768, 789, 1813, 1739, 104, 584, 1017, 1628
    ]
    normal_features = [
        136, 1385, 499, 1249, 1399, 1808, 1171, 384, 1878, 73
    ]

    new_weight[pneumonia_features] = 1.5
    new_weight[normal_features] = -1.5
    new_bias = -6.5

    return new_weight, new_bias
