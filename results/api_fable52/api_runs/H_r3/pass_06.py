# edit_v6.py
import numpy as np
import math

def edit(weight, bias):
    """weight: numpy array of the 2,048 current weights; bias: float. Return (new_weight, new_bias)."""
    # Pass 3 head with a broader pneumonia-side group: 220 features (separation >= 0.950)
    # at half the weight, instead of 102 features (separation >= 0.960) at full weight.
    # The two-level weighting from pass 5 and the always-on normal group from pass 4 are removed.
    core_pneumonia_features = [   # separation >= 0.960 (used since pass 1)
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
    extra_pneumonia_features = [  # separation 0.950 - 0.959 (new in this pass), one row per separation value
        1654, 799, 1914, 557, 1330, 580, 1519, 1392, 1791, 1818, 2039, 714,
        667, 1647, 1995, 908, 1500, 1619, 392, 928, 930, 1388, 628, 640, 200, 680, 8, 1770, 1965, 1972, 2045, 1025, 864,
        1430, 448, 1756, 43, 658, 540, 46, 1210, 1704,
        963, 1322, 1985, 413, 1970, 696, 1877, 1174, 1035, 1109, 1465, 636,
        889, 1681, 1918, 137, 1778, 689, 1984, 977, 1148, 604, 1552,
        372, 1410, 264, 287, 944, 962, 1359, 1084, 1495, 1541, 1591, 535, 1263,
        1864, 865, 1287, 723, 861, 1056, 1156, 1629, 1374, 1311, 1651, 1893, 622,
        382, 726, 1689, 925, 830, 5, 90,
        77, 1213, 1391, 523, 1803, 286, 1655, 786, 1716, 1387, 859,
        127, 160, 395, 1963, 468, 554, 233, 1613, 1703,
    ]
    sparse_normal_features = [    # separation <= 0.150 (used since pass 3)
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
    assert len(core_pneumonia_features) == 102
    assert len(extra_pneumonia_features) == 118
    assert len(sparse_normal_features) == 96
    all_idx = core_pneumonia_features + extra_pneumonia_features + sparse_normal_features
    assert len(set(all_idx)) == len(all_idx) == 316

    W_PNEUMONIA = 0.05       # hand-chosen: half of the pass 3 value, because the group is about twice as large
    W_SPARSE_NORMAL = -0.03  # unchanged from pass 3
    NEW_BIAS = -2.5          # unchanged from pass 3

    new_weight = np.zeros_like(weight)
    for i in core_pneumonia_features:
        new_weight[i] = W_PNEUMONIA
    for i in extra_pneumonia_features:
        new_weight[i] = W_PNEUMONIA
    for i in sparse_normal_features:
        new_weight[i] = W_SPARSE_NORMAL

    new_bias = NEW_BIAS
    return new_weight, new_bias
