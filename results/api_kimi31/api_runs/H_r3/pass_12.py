# edit_v12.py
import numpy as np
import math

def edit(weight, bias):
    """Blend trained-magnitude and uniform weighting of the same 40 features."""
    new_weight = np.zeros_like(weight)

    pneumonia = [
        2004, 1764, 768, 789, 1813, 1739, 104, 584, 1017, 1628,
        2031, 820, 268, 339, 1902, 926, 269, 629, 1338, 242
    ]
    normal = [
        136, 1385, 499, 1249, 1399, 1808, 1171, 384, 1878, 73,
        781, 712, 1823, 1894, 565, 1269, 811, 1631, 1044, 97
    ]

    # Average of (100 * trained weight) and (+/-1.5), per feature.
    new_weight[pneumonia] = 50.0 * weight[pneumonia] + 0.75
    new_weight[normal] = 50.0 * weight[normal] - 0.75

    # Average of the two corresponding logit offsets.
    new_bias = -6.5
    return new_weight, new_bias
