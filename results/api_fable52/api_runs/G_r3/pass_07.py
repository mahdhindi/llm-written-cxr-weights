# head_v7.py  (the 63-feature layer, with the consistently strongest features doubled)
import numpy as np
import math

def make_head():
    """Return (weight, bias): weight = 2,048 numbers for features 0..2047, bias = one float."""
    weight = np.zeros(2048)

    # ---- hand-chosen weight tiers (by typical numeric size of the feature; unchanged) ----
    W_LARGE = 0.15   # features whose values are around 1 or more
    W_MED   = 0.40   # features whose values are around 0.3 - 0.9
    W_SMALL = 1.00   # features whose values are around 0.1 - 0.3
    W_TINY  = 2.00   # features whose values are below 0.1
    W_F184  = 0.04   # f184 alone has values around 6 - 9

    # ---- 33 features HIGHER ON PNEUMONIA (chosen from batch 1; positive weights) ----
    pos_large = [1945, 1133]
    pos_med   = [2007, 101, 1808, 868, 948, 947, 927, 1029, 191]
    pos_small = [1363, 1401, 709, 1346, 902, 211, 102, 196, 956, 406, 60, 1613, 1225]
    pos_tiny  = [453, 1653, 1261, 1157, 1831, 1222, 230, 128]

    # ---- 30 features HIGHER ON NORMAL (chosen from batch 1; negative weights) ----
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

    # ---- the one change: "elite" features count double ----
    # Elite = separation >= 0.80 (pneumonia side) or <= 0.20 (normal side) in BOTH
    # batch 1 and batch 3. Batch 2 was not used, so it stays a clean test for this change.
    # Reason: with size tiers alone, the most reliable separators (e.g. f1582) moved the
    # class gap no more than middling ones (e.g. f927).
    ELITE = 2.0
    elite_pos = [1363, 1808, 453, 2007, 1346, 101, 1653]
    elite_neg = [1582, 1327, 1751, 573,
                 2043, 1766, 327, 1195, 1777, 1439, 1600, 186,
                 1132, 1318, 373]
    for i in elite_pos + elite_neg:
        weight[i] = weight[i] * ELITE

    # Global scale: doubling 22 features would widen the gap between the two class-average
    # logits from about 7.6 to about 10.5; 0.7 brings it back to about 7.3 (no effect on AUROC).
    S = 0.7
    weight = weight * S

    # Bias: the doubled normal-side features pull every logit down. By hand arithmetic the
    # midpoint of the class averages before bias is about -0.1 (batch 1) to +0.3 (batch 3);
    # +0.8 puts the cut-off roughly 1 below that midpoint.
    bias = 0.8
    return weight, bias
