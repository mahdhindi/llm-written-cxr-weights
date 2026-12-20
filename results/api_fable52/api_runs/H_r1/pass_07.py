# edit_v7.py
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

# Neutral "gain" features: always on (silent <= 0.06), no class separation (0.45-0.56),
# same mean in both classes. Their sum tracks overall activation level only.
NEUTRAL = [
    205, 1774, 1518, 1615, 647, 797, 1958, 706,
    1558, 1239, 843, 825, 919, 552, 503, 1881,
]

TRAINED_SHARE = 0.0     # trained weights removed (kept from pass 2)
POS_STEP = 0.06         # weight on each clean pneumonia feature (unchanged since pass 1)
NEUTRAL_STEP = 0.15     # weight (negative) on each neutral gain feature (new)
NEW_BIAS = -0.6         # pass-4 decision point (-1.3) moved up by the ~0.69 the neutral sum removes
TEMPERATURE = 1.0       # no shrink, so the neutral total can be read from the table


def edit(weight, bias):
    """weight: numpy array of the 2,048 current weights; bias: float. Return (new_weight, new_bias)."""
    new_weight = weight.copy() * TRAINED_SHARE

    for i in POS_SMALL:
        new_weight[i] = new_weight[i] + POS_STEP
    for i in POS_LARGE:
        new_weight[i] = new_weight[i] + 0.5 * POS_STEP
    for i in NEUTRAL:
        new_weight[i] = new_weight[i] - NEUTRAL_STEP

    new_bias = NEW_BIAS

    new_weight = new_weight * TEMPERATURE
    new_bias = new_bias * TEMPERATURE
    return new_weight, new_bias
