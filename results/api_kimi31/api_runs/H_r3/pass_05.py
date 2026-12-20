# edit_v5.py
import numpy as np
import math

def edit(weight, bias):
    """Strong 44-feature core plus a light pneumonia-only second tier."""
    new_weight = np.zeros_like(weight)

    pneumonia_core = [
        2004, 1764, 768, 789, 1813, 1739, 104, 584,
        1017, 1628, 2031, 820, 268, 339, 1902, 926,
        269, 629, 1338, 242, 2023, 829, 167, 1259,
    ]
    normal_core = [
        136, 1385, 499, 1249, 1399, 1808, 1171, 1878,
        384, 73, 781, 1823, 712, 1894, 565, 1631,
        811, 1269, 1044, 97,
    ]
    pneumonia_second = [
        588, 1457, 1554, 438, 402, 2028, 403, 2024,
        1903, 1273, 1214, 1708, 1549, 695, 466, 1264,
        1842, 1416, 1175, 227, 1730, 553, 1245, 1867,
    ]

    new_weight[pneumonia_core] = 0.30
    new_weight[normal_core] = -0.30
    new_weight[pneumonia_second] = 0.10

    new_bias = -1.6
    return new_weight, new_bias
