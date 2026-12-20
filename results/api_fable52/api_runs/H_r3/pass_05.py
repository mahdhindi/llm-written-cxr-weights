# edit_v5.py
import numpy as np
import math

def edit(weight, bias):
    """weight: numpy array of the 2,048 current weights; bias: float. Return (new_weight, new_bias)."""
    # Pass 3 head (sharp pneumonia-side features + weak sparse normal-side features),
    # with the 13 largest-valued pneumonia-side features given half weight so they do not dominate the sum.
    # The always-on normal-side group tested in pass 4 is removed (it did not help).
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
    # Members of the list above whose values run about 2-4x larger than the rest.
    large_valued_pneumonia_features = [
        2023, 1813, 167, 873, 768, 1457, 1867, 1549, 2004, 1628,
        1988, 1842, 1708,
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
    assert len(top_pneumonia_features) == 102 and len(set(top_pneumonia_features)) == 102
    assert len(large_valued_pneumonia_features) == 13
    assert set(large_valued_pneumonia_features) <= set(top_pneumonia_features)
    assert len(sparse_normal_features) == 96 and len(set(sparse_normal_features)) == 96
    assert not set(top_pneumonia_features) & set(sparse_normal_features)

    W_PNEUMONIA = 0.10        # unchanged from pass 1 / pass 3
    W_PNEUMONIA_LARGE = 0.05  # hand-chosen: half weight for the 13 large-valued features
    W_SPARSE_NORMAL = -0.03   # unchanged from pass 3
    NEW_BIAS = -2.2           # pass 3 bias (-2.5) plus 0.3 to offset the halved features

    new_weight = np.zeros_like(weight)
    for i in top_pneumonia_features:
        new_weight[i] = W_PNEUMONIA
    for i in large_valued_pneumonia_features:
        new_weight[i] = W_PNEUMONIA_LARGE
    for i in sparse_normal_features:
        new_weight[i] = W_SPARSE_NORMAL

    new_bias = NEW_BIAS
    return new_weight, new_bias
