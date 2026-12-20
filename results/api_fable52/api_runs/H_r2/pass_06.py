# edit_v6.py
import numpy as np
import math

def edit(weight, bias):
    """weight: numpy array of the 2,048 current weights; bias: float. Return (new_weight, new_bias)."""
    # All 167 pneumonia-side features with separation >= 0.955 on the practice X-rays,
    # split into three loudness tiers by their mean activation on pneumonia images.

    # Loud: mean on pneumonia images above about 0.85
    LOUD = [
        2004, 768, 1813, 1628, 2023, 167, 1457, 1708, 1549, 1842, 1867,   # from pass 5
        1988, 873, 1619, 200, 864,                                        # new
    ]
    # Medium: mean on pneumonia images about 0.5 to 0.85
    MEDIUM = [
        789, 1739, 584, 2031, 242, 1554, 438, 2028, 2024, 466, 1264, 1416, 1730,   # from pass 5
        1510, 1308, 1145, 1353, 1938, 1671, 446, 1745, 1487, 831, 197, 149, 340,
        118, 1020, 1837, 450, 1128, 1914, 1818, 714, 628, 1430, 448, 540, 413,
        1970, 696, 1109, 137, 1778, 689,                                           # new
    ]
    # Quiet: mean on pneumonia images below about 0.5
    QUIET = [
        1764, 104, 1017, 820, 268, 339, 1902, 926, 269, 629,
        1338, 829, 1259, 588, 402, 403, 1903, 1273, 1214, 695,
        1175, 227, 553, 1245, 846, 1768, 1508,                                     # from pass 5
        2042, 1454, 744, 1313, 1801, 353, 122, 954, 1561, 159,
        702, 289, 984, 1453, 1925, 1559, 1712, 983, 641, 1645,
        307, 1685, 1749, 1165, 1684, 322, 193, 1583, 615, 1585,
        1809, 1654, 799, 557, 1330, 580, 1519, 1392, 1791, 2039,
        667, 1647, 1995, 908, 1500, 392, 928, 930, 1388, 640,
        680, 8, 1770, 1965, 1972, 2045, 1025, 1756, 43, 658,
        46, 1210, 1704, 963, 1322, 1985, 1877, 1174, 1035, 1465,
        636, 889, 1681, 1918, 1984, 977, 1148, 604, 1552,                          # new
    ]
    assert len(set(LOUD)) == 16 and len(set(MEDIUM)) == 45 and len(set(QUIET)) == 106
    assert len(set(LOUD) | set(MEDIUM) | set(QUIET)) == 167

    W_LOUD = 0.015     # same 1 : 2 : 3 ratio as pass 5, scaled by 0.3 for the wider group
    W_MEDIUM = 0.030
    W_QUIET = 0.045
    NEW_BIAS = -1.7    # centres the class means (about +0.5 and +2.9) around logit 0

    new_weight = np.zeros_like(weight)
    for i in LOUD:
        new_weight[i] = W_LOUD
    for i in MEDIUM:
        new_weight[i] = W_MEDIUM
    for i in QUIET:
        new_weight[i] = W_QUIET
    new_bias = NEW_BIAS
    return new_weight, new_bias
