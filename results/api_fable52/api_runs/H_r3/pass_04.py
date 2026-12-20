# edit_v4.py
import numpy as np
import math

def edit(weight, bias):
    """weight: numpy array of the 2,048 current weights; bias: float. Return (new_weight, new_bias)."""
    # Pass 3 head, plus a new group: "always-on" normal-side features (rarely silent, higher on normal),
    # which keep a graded value on every image and so might rank the stubborn normal images.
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
    sparse_normal_features = [
        136, 1385, 499, 1249, 1399, 1808, 1171, 384, 1878, 73,
        781, 712, 1823, 1894, 565, 1269, 811, 1631, 1044, 97,
        415, 1633, 573, 899, 460, 1722, 114, 1805, 1746, 1000,
        1608, 988, 2034, 249, 672, 296, 1155, 793, 41, 571,
        500, 623, 169, 1048, 856, 822, 1139, 1085, 1635, 1929,
        1996, 801, 1151, 1295, 1776, 1336, 2012, 437, 985, 1869,
        1826, 637, 1888, 973, 394, 407, 1471, 582, 155, 1897,
        608, 1707, 1626, 922, 1439, 1373, 1332, 331, 67, 740,
        2001, 1525, 621, 1738, 1379, 177, 376, 2006, 1892, 1268,
        315, 1442, 1037, 1059, 1419, 1792,
    ]
    dense_normal_features = [
        1355, 853, 1702, 238, 1426, 1873, 1953, 1423, 1344, 1758,
        1908, 1100, 79, 1299, 1096, 1623, 1875, 691, 1940, 470,
        295,
    ]
    assert len(top_pneumonia_features) == 102 and len(set(top_pneumonia_features)) == 102
    assert len(sparse_normal_features) == 96 and len(set(sparse_normal_features)) == 96
    assert len(dense_normal_features) == 21 and len(set(dense_normal_features)) == 21
    all_idx = top_pneumonia_features + sparse_normal_features + dense_normal_features
    assert len(set(all_idx)) == len(all_idx)

    W_PNEUMONIA = 0.10       # unchanged from pass 1 / pass 3
    W_SPARSE_NORMAL = -0.03  # unchanged from pass 3
    W_DENSE_NORMAL = -0.20   # new, hand-chosen: few features, so a larger weight to make the test visible
    NEW_BIAS = -2.0          # pass 3 bias (-2.5) plus 0.5 to offset the new group's average pull on pneumonia images

    new_weight = np.zeros_like(weight)
    for i in top_pneumonia_features:
        new_weight[i] = W_PNEUMONIA
    for i in sparse_normal_features:
        new_weight[i] = W_SPARSE_NORMAL
    for i in dense_normal_features:
        new_weight[i] = W_DENSE_NORMAL

    new_bias = NEW_BIAS
    return new_weight, new_bias
