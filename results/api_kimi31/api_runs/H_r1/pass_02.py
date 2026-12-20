# edit_v2.py
import numpy as np
import math

def edit(weight, bias):
    """Retain sign repairs and emphasize the clearest bidirectional feature evidence."""
    new_weight = weight.copy()

    flip_to_positive = [51, 520, 851, 947, 1363, 1611, 1876, 1935]
    for i in flip_to_positive:
        new_weight[i] = abs(weight[i])

    clear_mismatches = [
        205, 251, 659, 679, 752, 809, 1160, 1186, 1193,
        1298, 1346, 1402, 1476, 1667, 1774
    ]
    for i in clear_mismatches:
        new_weight[i] = 0.0

    strongest_pneumonia = [
        2004, 1764, 768, 789, 1813, 1739, 104, 584, 1017, 1628,
        2031, 820, 268, 339, 1902, 926, 269, 629, 1338, 242
    ]
    strongest_normal = [
        136, 1385, 499, 1249, 1399, 1808, 1171, 1878, 384, 73,
        781, 712, 1823, 1894, 565, 1631, 811, 1269, 1044, 97
    ]

    for i in strongest_pneumonia + strongest_normal:
        new_weight[i] = 6.0 * new_weight[i]

    new_bias = bias - 2.5
    return new_weight, new_bias
