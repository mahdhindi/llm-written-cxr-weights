# edit_v5.py
import numpy as np
import math

def edit(weight, bias):
    """Test whether further dominance of the validated 60-feature core helps."""
    new_weight = weight.copy()

    disagreements = [
        51, 205, 251, 391, 520, 809, 851, 947, 1186, 1298,
        1346, 1363, 1558, 1611, 1615, 1667, 1774, 1876, 1958,
        659, 679, 752, 920, 1193, 1402
    ]
    new_weight[disagreements] = 0.0

    strongest_pneumonia = [
        2004, 1764, 768, 789, 1813, 1739, 104, 584, 1017, 1628,
        2031, 820, 268, 339, 1902, 926, 269, 629, 1338, 242,
        2023, 829, 167, 1259, 588, 1457, 1554, 438, 402, 2028
    ]
    strongest_normal = [
        136, 1385, 499, 1249, 1399, 1808, 1171, 384, 1878, 73,
        781, 712, 1823, 1894, 565, 1269, 811, 1631, 1044, 97,
        415, 1633, 573, 899, 460, 1722, 114, 1805, 1746, 1000
    ]

    new_weight[strongest_pneumonia] *= 100.0
    new_weight[strongest_normal] *= 100.0

    new_bias = bias - 20.0
    return new_weight, new_bias
