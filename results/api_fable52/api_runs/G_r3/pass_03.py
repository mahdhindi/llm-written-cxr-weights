# head_v3.py
import numpy as np
import math

def make_head():
    """Return (weight, bias): weight = 2,048 numbers for features 0..2047, bias = one float."""
    weight = np.zeros(2048)

    # Global scale: 93 features instead of 63 would widen the logit spread by about half;
    # 0.7 keeps the spread near the pass-1 level (no effect on ranking / AUROC).
    S = 0.7

    # ---- hand-chosen weight tiers (by typical numeric size of the feature) ----
    W_LARGE = 0.15   # values around 1 or more
    W_MED   = 0.40   # values around 0.3 - 0.9
    W_SMALL = 1.00   # values around 0.1 - 0.3
    W_TINY  = 2.00   # values around 0.05 - 0.1
    W_MICRO = 4.00   # values below 0.05
    W_F184  = 0.04   # f184 alone has values around 6 - 9

    # ---- HIGHER ON PNEUMONIA (positive weights) ----
    # originals that kept separation >= 0.70 on the fresh batch (f60, f1029, f1225 dropped)
    pos_large = [1945, 1133]
    pos_med   = [2007, 101, 1808, 868, 948, 947, 927, 191]
    pos_small = [1363, 1401, 709, 1346, 902, 211, 102, 196, 956, 406, 1613]
    pos_tiny  = [453, 1653, 1261, 1157, 1831, 1222, 230, 128]
    # additions: separation >= 0.73 in BOTH batches seen so far
    pos_large += [590]
    pos_small += [1316, 1000, 1329, 98, 1372]
    pos_tiny  += [2024, 1350, 1619, 1259, 1903, 431, 1481]
    pos_micro  = [797, 564]

    # ---- HIGHER ON NORMAL (negative weights) ----
    # originals that kept separation <= 0.27 on the fresh batch (f883, f1110, f1375 dropped)
    neg_large = [1582, 1327, 1751, 573, 1793, 1617]
    neg_med   = [1766, 327, 1600, 186, 2043, 1777, 1439, 150, 1195, 423, 439]
    neg_small = [546, 1659, 1132, 373, 1260, 1368, 429, 1744, 1318, 587]
    # additions: separation <= 0.235 in BOTH batches, not silent on most images
    neg_large += [243]
    neg_med   += [672, 1209, 811, 781, 203, 1514, 1438, 1134, 1830]
    neg_small += [1951, 903, 447, 2022, 764, 284, 1621]
    neg_tiny   = [436, 506, 379, 1708]

    for i in pos_large:
        weight[i] = +W_LARGE * S
    for i in pos_med:
        weight[i] = +W_MED * S
    for i in pos_small:
        weight[i] = +W_SMALL * S
    for i in pos_tiny:
        weight[i] = +W_TINY * S
    for i in pos_micro:
        weight[i] = +W_MICRO * S
    weight[184] = +W_F184 * S

    for i in neg_large:
        weight[i] = -W_LARGE * S
    for i in neg_med:
        weight[i] = -W_MED * S
    for i in neg_small:
        weight[i] = -W_SMALL * S
    for i in neg_tiny:
        weight[i] = -W_TINY * S

    # Bias: the extra normal-side features pull all logits down, and pass 2 showed the
    # cut-off was too strict for pneumonia (24 missed vs 2 false alarms). +0.5 places the
    # cut-off about 1.0 below the midpoint of the two class-average logits.
    bias = 0.5
    return weight, bias
