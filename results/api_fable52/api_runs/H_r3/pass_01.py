# edit_v1.py
import numpy as np
import math

def edit(weight, bias):
    """weight: numpy array of the 2,048 current weights; bias: float. Return (new_weight, new_bias)."""
    # Diagnostic / candidate head: use only the sharpest pneumonia-side features
    # (separation >= 0.960 in the PASS 0 feature report), all with one hand-chosen weight.
    top_pneumonia_features = [
        2004, 1764, 768, 789, 1813, 1739, 104, 584, 1017, 1628,
        2031, 820, 268, 339, 1902, 926, 269, 629, 1338, 242,
        2023, 829, 167, 1259, 588, 1457, 1554, 438, 402, 2028,
        403, 2024, 1903, 1273, 1214, 1708, 1549, 695, 466, 1264,
        1842, 1416, 1175, 227, 1730, 553, 1245, 1867, 846, 1768,
        1508, 2042, 1454, 744, 1313, 1510, 1801, 353, 1308, 122,
        954, 1561, 159, 702, 289, 984, 1453, 1145, 1925, 1353,
        1559, 1938, 1712, 983, 641, 1988, 1671, 446, 1645, 307,
        1745, 1685, 1749, 1165, 1487, 831, 1684, 322, 197, 193,
        149, 340, 118, 1020, 1583, 615, 1585, 873, 1837, 450,
        1128, 1809,
    ]
    assert len(top_pneumonia_features) == 102
    assert len(set(top_pneumonia_features)) == 102

    W_PNEUMONIA = 0.10   # one equal, hand-chosen weight for every selected feature
    NEW_BIAS = -2.5      # hand-chosen: sits between the expected class means of the new logit

    new_weight = np.zeros_like(weight)          # all other features switched off for this test
    for i in top_pneumonia_features:
        new_weight[i] = W_PNEUMONIA

    new_bias = NEW_BIAS
    return new_weight, new_bias
