# edit_v6.py
import numpy as np
import math

def edit(weight, bias):
    """Ablate feature-set growth: 60 pneumonia features, only the original 20 normal features."""
    new_weight = np.zeros_like(weight)

    pneumonia = [
        2004, 1764, 768, 789, 1813, 1739, 104, 584, 1017, 1628,
        2031, 820, 268, 339, 1902, 926, 269, 629, 1338, 242,
        2023, 829, 167, 1259, 588, 1457, 1554, 438, 402, 2028,
        403, 2024, 1903, 1273, 1214, 1708, 1549, 695, 466, 1264,
        1842, 1416, 1175, 227, 1730, 553, 1245, 1867, 846, 1768,
        1508, 2042, 1454, 744, 1313, 1510, 1801, 353, 1308, 122
    ]
    normal = [
        136, 1385, 499, 1249, 1399, 1808, 1171, 1878, 384, 73,
        781, 712, 1823, 1894, 565, 1631, 811, 1269, 1044, 97
    ]

    for i in pneumonia + normal:
        new_weight[i] = 12.0 * weight[i]

    return new_weight, -3.0
