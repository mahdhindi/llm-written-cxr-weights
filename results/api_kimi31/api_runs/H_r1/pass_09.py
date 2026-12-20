# edit_v9.py
import numpy as np
import math

def edit(weight, bias):
    """Test a modest equal-weight expansion of the best sparse head."""
    new_weight = np.zeros_like(weight)

    pneumonia = [
        2004, 1764, 768, 789, 1813, 1739, 104, 584, 1017, 1628,
        2031, 820, 268, 339, 1902, 926, 269, 629, 1338, 242,
        2023, 829, 167, 1259, 588, 1457, 1554, 438, 402, 2028,
        403, 2024, 1903, 1273, 1214, 1708, 1549, 695, 466, 1264
    ]
    normal = [
        136, 1385, 499, 1249, 1399, 1808, 1171, 1878, 384, 73,
        781, 712, 1823, 1894, 565, 1631, 811, 1269, 1044, 97,
        415, 1633, 573, 899, 114, 1722, 1805, 1746, 1000, 1608,
        988, 2034, 249, 672, 296, 1155, 793, 41, 571, 500
    ]

    for i in pneumonia:
        new_weight[i] = 0.1
    for i in normal:
        new_weight[i] = -0.1

    return new_weight, 0.5
