# edit_v19.py
import numpy as np
import math

def edit(weight, bias):
    """Combine the validated sparse core with the original full-layer evidence."""
    new_weight = weight.copy()

    pneumonia = [
        2004, 1764, 768, 789, 1813, 1739, 104, 584, 1017, 1628
    ]
    normal = [
        136, 1385, 499, 1249, 1399, 1808, 1171, 384, 1878, 73
    ]

    # Original trained logit plus the sparse core logit.
    new_weight[pneumonia] += 1.5
    new_weight[normal] -= 1.5

    new_bias = -5.0
    return new_weight, new_bias
