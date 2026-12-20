# edit_v11.py
import numpy as np
import math

def edit(weight, bias):
    """Equal-strength ensemble of the top 20 features per direction."""
    new_weight = np.zeros_like(weight)

    pneumonia = [
        2004, 1764, 768, 789, 1813, 1739, 104, 584, 1017, 1628,
        2031, 820, 268, 339, 1902, 926, 269, 629, 1338, 242
    ]
    normal = [
        136, 1385, 499, 1249, 1399, 1808, 1171, 384, 1878, 73,
        781, 712, 1823, 1894, 565, 1269, 811, 1631, 1044, 97
    ]

    new_weight[pneumonia] = 1.5
    new_weight[normal] = -1.5
    new_bias = -1.0
    return new_weight, new_bias
