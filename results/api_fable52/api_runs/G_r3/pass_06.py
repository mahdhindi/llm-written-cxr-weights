# head_v6.py  (the original 63-feature layer from head_v1.py, weights unchanged;
#              only the bias differs. Run on batch 3 for a clean comparison with head_v3.)
import numpy as np
import math

def make_head():
    """Return (weight, bias): weight = 2,048 numbers for features 0..2047, bias = one float."""
    weight = np.zeros(2048)

    # ---- hand-chosen weight tiers (by typical numeric size of the feature) ----
    W_LARGE = 0.15   # features whose values are around 1 or more
    W_MED   = 0.40   # features whose values are around 0.3 - 0.9
    W_SMALL = 1.00   # features whose values are around 0.1 - 0.3
    W_TINY  = 2.00   # features whose values are below 0.1
    W_F184  = 0.04   # f184 alone has values around 6 - 9

    # ---- 33 features that were clearly HIGHER ON PNEUMONIA in pass 0 (positive weights) ----
    pos_large = [1945, 1133]
    pos_med   = [2007, 101, 1808, 868, 948, 947, 927, 1029, 191]
    pos_small = [1363, 1401, 709, 1346, 902, 211, 102, 196, 956, 406, 60, 1613, 1225]
    pos_tiny  = [453, 1653, 1261, 1157, 1831, 1222, 230, 128]

    # ---- 30 features that were clearly HIGHER ON NORMAL in pass 0 (negative weights) ----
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

    # Bias: was -1.0. On batch 2 that cut-off missed 24 pneumonia images against 2 false
    # alarms. 0.0 puts the cut-off about 1 below the midpoint of the two class-average
    # logits (-3.2 and +5.5 before bias on batch 1), the same placement that gave the
    # 38-feature layer balanced sensitivity and specificity on clean images.
    # The bias does not change the ranking, so AUROC is comparable with earlier passes.
    bias = 0.0
    return weight, bias
