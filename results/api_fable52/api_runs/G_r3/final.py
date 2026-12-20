# head_final.py  (the plain 63-feature layer; identical to head_v9.py)
import numpy as np
import math

def make_head():
    """Return (weight, bias): weight = 2,048 numbers for features 0..2047, bias = one float."""
    weight = np.zeros(2048)

    # ---- hand-chosen weight tiers (by typical numeric size of the feature) ----
    # Chosen only so that numerically large features do not drown out small ones;
    # every feature in a tier gets the same magnitude, the sign is the side it favours.
    W_LARGE = 0.15   # features whose values are around 1 or more
    W_MED   = 0.40   # features whose values are around 0.3 - 0.9
    W_SMALL = 1.00   # features whose values are around 0.1 - 0.3
    W_TINY  = 2.00   # features whose values are below 0.1
    W_F184  = 0.04   # f184 alone has values around 6 - 9

    # ---- 33 features that were clearly HIGHER ON PNEUMONIA in batch 1 (positive weights) ----
    # All 33 kept their direction on both later batches.
    pos_large = [1945, 1133]
    pos_med   = [2007, 101, 1808, 868, 948, 947, 927, 1029, 191]
    pos_small = [1363, 1401, 709, 1346, 902, 211, 102, 196, 956, 406, 60, 1613, 1225]
    pos_tiny  = [453, 1653, 1261, 1157, 1831, 1222, 230, 128]

    # ---- 30 features that were clearly HIGHER ON NORMAL in batch 1 (negative weights) ----
    # All 30 kept their direction on both later batches.
    neg_large = [1582, 1327, 1751, 573, 1793, 1110, 1617]
    neg_med   = [1766, 327, 1600, 186, 2043, 883, 1777, 1375, 1439, 150, 1195, 423, 439]
    neg_small = [546, 1659, 1132, 373, 1260, 1368, 429, 1744, 1318, 587]

    for i in pos_large:
        weight[i] = +W_LARGE
    for i in pos_med:
        weight[i] = +W_MED
    for i in pos_small:
        weight[i] = +W_SMALL
    for i in pos_tiny:
        weight[i] = +W_TINY
    weight[184] = +W_F184

    for i in neg_large:
        weight[i] = -W_LARGE
    for i in neg_med:
        weight[i] = -W_MED
    for i in neg_small:
        weight[i] = -W_SMALL

    # Bias: -1.0 was too strict on batch 2 (24 missed pneumonia vs 2 false alarms);
    # 0.0 was too lenient on batch 3 (8 missed vs 14 false alarms). -0.5 is the halfway
    # point (pass 9, mostly batch 3: 11 missed vs 9 false alarms), chosen to keep
    # sensitivity and specificity similar because the class mix of the scoring set is unknown.
    bias = -0.5
    return weight, bias
