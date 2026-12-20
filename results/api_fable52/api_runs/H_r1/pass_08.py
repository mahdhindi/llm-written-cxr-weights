# edit_v8.py
import numpy as np
import math

# Pneumonia-side features with separation >= 0.960 on the practice X-rays (the pass-4 committee)
POS_SMALL_A = [
    1764, 789, 1739, 104, 584, 1017, 2031, 820, 268, 339,
    1902, 926, 269, 629, 1338, 242, 829, 1259, 588, 1554,
    438, 402, 2028, 403, 2024, 1903, 1273, 1214, 695, 466,
    1264, 1416, 1175, 227, 1730, 553, 1245, 846, 1768, 1508,
    2042, 1454, 744, 1313, 1510, 1801, 353, 1308, 122, 954,
    1561, 159, 702, 289, 984, 1453, 1145, 1925, 1353, 1559,
    1938, 1712, 983, 641, 1671, 446, 1645, 307, 1745, 1685,
    1749, 1165, 1487, 831, 1684, 322, 197, 193, 149, 340,
    118, 1020, 1583, 615, 1585, 1837, 450, 1128, 1809,
]
POS_LARGE_A = [2004, 768, 1813, 1628, 2023, 167, 1457, 1708, 1549, 1842, 1867, 1988, 873]

# Extension: pneumonia-side features with separation 0.950-0.959 (new in this pass)
POS_SMALL_B = [
    1654, 799, 1914, 557, 1330, 580, 1519, 1392, 1791, 1818, 2039, 714,
    667, 1647, 1995, 908, 1500, 392, 928, 930, 1388, 628, 640, 680,
    8, 1770, 1965, 1972, 2045, 1025,
    1430, 448, 1756, 43, 658, 540, 46, 1210, 1704,
    963, 1322, 1985, 413, 1970, 696, 1877, 1174, 1035, 1109, 1465, 636,
    889, 1681, 1918, 137, 1778, 689, 1984, 977, 1148, 604, 1552,
    372, 1410, 264, 287, 944, 962, 1359, 1084, 1495, 1541, 1591, 535, 1263,
    1864, 865, 1287, 723, 861, 1156, 1629, 1374, 1311, 1651, 1893, 622,
    382, 726, 1689, 925, 830, 5, 90,
    77, 1213, 1391, 523, 286, 1655, 786, 1716, 1387, 859,
    127, 160, 395, 1963, 468, 233, 1613, 1703,
]
# Same band, large-valued (pneumonia mean above ~0.85): half step
POS_LARGE_B = [1619, 200, 864, 1056, 1803, 554]

TRAINED_SHARE = 0.0    # trained weights removed (kept from pass 2)
POS_STEP = 0.03        # half the pass-4 step, because the committee is about twice as large
NEW_BIAS = -1.7        # pass-4 gap point (-1.62) rescaled for the ~5% larger total
TEMPERATURE = 1.0      # no shrink; logit + 1.7 is the committee total


def edit(weight, bias):
    """weight: numpy array of the 2,048 current weights; bias: float. Return (new_weight, new_bias)."""
    new_weight = weight.copy() * TRAINED_SHARE

    for i in POS_SMALL_A + POS_SMALL_B:
        new_weight[i] = new_weight[i] + POS_STEP
    for i in POS_LARGE_A + POS_LARGE_B:
        new_weight[i] = new_weight[i] + 0.5 * POS_STEP

    new_bias = NEW_BIAS

    new_weight = new_weight * TEMPERATURE
    new_bias = new_bias * TEMPERATURE
    return new_weight, new_bias
