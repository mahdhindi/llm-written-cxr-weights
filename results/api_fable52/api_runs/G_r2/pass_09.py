# head_v9.py  (identical values to head_v7 / head_v8; re-run unchanged to compare with head_v1 on batch 3)
import numpy as np
import math

def make_head():
    """Return (weight, bias): weight = 2,048 numbers for features 0..2047, bias = one float."""
    weight = np.zeros(2048)

    # Hand-chosen magnitudes per activation-size bucket (design constants, unchanged since v1).
    W_LARGE = 0.03   # typical activation ~5-9
    W_MEDIUM = 0.15  # typical activation ~0.6-3
    W_SMALL = 0.30   # typical activation ~0.15-0.6
    W_TINY = 0.60    # typical activation < ~0.2

    # ---- Features HIGHER on pneumonia (positive weight) ----
    pos_large = [184]
    pos_medium = [1945, 1133, 2007, 821, 590, 927]             # v1 minus 1747, 762
    pos_small = [1808, 101, 868, 948, 947, 1346, 1401, 191, 2041,
                 1225, 956, 196, 211]                           # v1 minus 1029, 60
    pos_tiny = [1363, 709, 453, 1653, 1261, 1157, 1831, 1222, 902, 102,
                230, 128, 406, 1613, 1619, 1372]

    # ---- Features HIGHER on normal (negative weight) ----
    neg_medium = [1582, 1327, 1751, 573, 1793, 327, 1617, 1110]  # v1 minus 2013
    neg_small = [1766, 1600, 186, 2043, 883, 1439, 1375, 439, 1777, 1195,
                 423, 150, 1514, 1209, 672, 1438, 203, 1830]
    neg_tiny = [546, 1659, 1132, 373, 1260, 1368, 429, 1744, 1318, 587,
                764, 1621, 284, 62, 1471, 447]

    for i in pos_large:
        weight[i] = +W_LARGE
    for i in pos_medium:
        weight[i] = +W_MEDIUM
    for i in pos_small:
        weight[i] = +W_SMALL
    for i in pos_tiny:
        weight[i] = +W_TINY

    for i in neg_medium:
        weight[i] = -W_MEDIUM
    for i in neg_small:
        weight[i] = -W_SMALL
    for i in neg_tiny:
        weight[i] = -W_TINY

    # Bias unchanged (+0.6 = v1's +0.2 plus 0.4 to offset the five removed features).
    # Pass 7: sens 0.926 / spec 0.910; Pass 8: sens 0.883 / spec 0.950 -- the same
    # batch-to-batch pattern v1 showed, so no adjustment.
    bias = 0.6
    return weight, bias
