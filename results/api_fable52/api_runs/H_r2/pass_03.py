# edit_v3.py
import numpy as np
import math

def edit(weight, bias):
    """weight: numpy array of the 2,048 current weights; bias: float. Return (new_weight, new_bias)."""
    # Tier 1: the 51 pneumonia-side features of passes 1-2 (separation >= 0.965)
    TIER1 = [
        2004, 1764, 768, 789, 1813, 1739, 104, 584, 1017, 1628,
        2031, 820, 268, 339, 1902, 926, 269, 629, 1338, 242,
        2023, 829, 167, 1259, 588, 1457, 1554, 438, 402, 2028,
        403, 2024, 1903, 1273, 1214, 1708, 1549, 695, 466, 1264,
        1842, 1416, 1175, 227, 1730, 553, 1245, 1867, 846, 1768,
        1508,
    ]
    # Tier 2: the next 116 pneumonia-side features in the report (separation 0.955 to 0.964)
    TIER2 = [
        2042, 1454, 744, 1313, 1510, 1801, 353, 1308,
        122, 954, 1561, 159, 702, 289, 984, 1453, 1145,
        1925, 1353, 1559, 1938, 1712, 983, 641, 1988, 1671, 446, 1645,
        307, 1745, 1685, 1749, 1165, 1487, 831, 1684, 322, 197, 193, 149, 340,
        118, 1020, 1583, 615, 1585, 873, 1837, 450, 1128, 1809,
        1654, 799, 1914, 557, 1330, 580, 1519, 1392, 1791, 1818, 2039, 714,
        667, 1647, 1995, 908, 1500, 1619, 392, 928, 930, 1388, 628, 640, 200,
        680, 8, 1770, 1965, 1972, 2045, 1025, 864,
        1430, 448, 1756, 43, 658, 540, 46, 1210, 1704,
        963, 1322, 1985, 413, 1970, 696, 1877, 1174, 1035, 1109, 1465, 636,
        889, 1681, 1918, 137, 1778, 689, 1984, 977, 1148, 604, 1552,
    ]
    assert len(set(TIER1)) == 51 and len(set(TIER2)) == 116
    assert not (set(TIER1) & set(TIER2))

    W_PNEUMONIA = 0.035  # flat; keeps class means near +0.6 / +3.0 with 167 features
    NEW_BIAS = -1.8      # unchanged from pass 2

    new_weight = np.zeros_like(weight)
    for i in TIER1 + TIER2:
        new_weight[i] = W_PNEUMONIA
    new_bias = NEW_BIAS
    return new_weight, new_bias
