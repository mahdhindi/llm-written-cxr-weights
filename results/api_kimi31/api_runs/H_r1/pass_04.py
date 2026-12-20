# edit_v4.py
import numpy as np
import math

def edit(weight, bias):
    """Use a sparse head made only from the clearest pneumonia and normal features."""
    new_weight = np.zeros_like(weight)

    strongest_pneumonia = [
        2004, 1764, 768, 789, 1813, 1739, 104, 584, 1017, 1628,
        2031, 820, 268, 339, 1902, 926, 269, 629, 1338, 242
    ]
    strongest_normal = [
        136, 1385, 499, 1249, 1399, 1808, 1171, 1878, 384, 73,
        781, 712, 1823, 1894, 565, 1631, 811, 1269, 1044, 97
    ]

    for i in strongest_pneumonia + strongest_normal:
        new_weight[i] = 12.0 * weight[i]

    return new_weight, 0.0
