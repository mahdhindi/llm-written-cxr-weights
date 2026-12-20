# edit_final.py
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

TRAINED_SHARE = 0.0    # trained weights removed (kept since pass 2)
POS_STEP = 0.06        # weight on each clean pneumonia feature (unchanged since pass 1)
NEW_BIAS = -1.62       # decision point in the empty gap of pneumonia scores seen in pass 4
TEMPERATURE = 1.0      # no shrink


def edit(weight, bias):
    """weight: numpy array of the 2,048 current weights; bias: float. Return (new_weight, new_bias)."""
    new_weight = weight.copy() * TRAINED_SHARE

    for i in POS_SMALL:
        new_weight[i] = new_weight[i] + POS_STEP
    for i in POS_LARGE:
        new_weight[i] = new_weight[i] + 0.5 * POS_STEP

    new_bias = NEW_BIAS

    new_weight = new_weight * TEMPERATURE
    new_bias = new_bias * TEMPERATURE
    return new_weight, new_bias
