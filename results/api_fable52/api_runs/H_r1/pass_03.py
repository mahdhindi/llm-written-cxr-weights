# edit_v3.py
import numpy as np
import math

# Cleanest pneumonia-side features on the practice X-rays (separation >= 0.960), ordinary scale
POS_SMALL = [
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
# Same quality, but large-valued features (pneumonia mean above ~0.85): half step
POS_LARGE = [2004, 768, 1813, 1628, 2023, 167, 1457, 1708, 1549, 1842, 1867, 1988, 873]

# Cleanest normal-side features (separation <= 0.150), ordinary scale
NEG_SMALL = [
    499, 1399, 73, 712, 1894, 1269, 811, 1631, 899, 460,
    1722, 114, 1805, 1746, 1608, 988, 2034, 672, 1155, 41,
    571, 500, 623, 169, 1048, 856, 822, 1139, 1085, 1635,
    1996, 801, 1151, 1295, 1776, 1336, 2012, 437, 985, 1869,
    1826, 637, 1888, 394, 407, 1471, 582, 155, 1897, 608,
    1626, 922, 1439, 1373, 1332, 331, 67, 740, 2001, 1525,
    621, 1379, 177, 376, 2006, 1892, 1268, 315, 1442, 1037,
    1059, 1419, 1792,
]
# Same quality, but large-valued features (normal mean above 0.5): half step
NEG_LARGE = [
    136, 1385, 1249, 1808, 1171, 384, 1878, 781, 1823, 565,
    1044, 97, 415, 1633, 573, 1000, 249, 296, 793, 1929,
    973, 1707, 1738,
]

TRAINED_SHARE = 0.0    # trained weights removed (kept from pass 2)
POS_STEP = 0.06        # weight on each clean pneumonia feature (unchanged)
NEG_STEP = 0.20        # weight (negative) on each clean normal feature (pass 2 used 0.10)
NEW_BIAS = -1.0        # decision point for the new score
TEMPERATURE = 0.5      # global shrink of the logit (no effect on ranking or decisions)


def edit(weight, bias):
    """weight: numpy array of the 2,048 current weights; bias: float. Return (new_weight, new_bias)."""
    new_weight = weight.copy() * TRAINED_SHARE

    for i in POS_SMALL:
        new_weight[i] = new_weight[i] + POS_STEP
    for i in POS_LARGE:
        new_weight[i] = new_weight[i] + 0.5 * POS_STEP
    for i in NEG_SMALL:
        new_weight[i] = new_weight[i] - NEG_STEP
    for i in NEG_LARGE:
        new_weight[i] = new_weight[i] - 0.5 * NEG_STEP

    new_bias = NEW_BIAS

    new_weight = new_weight * TEMPERATURE
    new_bias = new_bias * TEMPERATURE
    return new_weight, new_bias
