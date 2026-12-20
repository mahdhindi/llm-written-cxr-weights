# head_final.py
import numpy as np
import math

def make_head():
    """Return (weight, bias): weight = 2,048 numbers for features 0..2047, bias = one float."""
    weight = np.zeros(2048)

    # Hand-chosen magnitudes per activation-size bucket (design constants, unchanged since v1).
    # Smaller typical activation -> larger weight, so no single feature dominates the logit.
    W_LARGE = 0.03   # typical activation ~5-9
    W_MEDIUM = 0.15  # typical activation ~0.6-3
    W_SMALL = 0.30   # typical activation ~0.15-0.6
    W_TINY = 0.60    # typical activation < ~0.2

    # ---- Features consistently HIGHER on pneumonia (positive weight) ----
    # Chosen from the batch-1 report; f1747, f762, f1029, f60 removed because they
    # were weak on both batch 2 and batch 3.
    pos_large = [184]
    pos_medium = [1945, 1133, 2007, 821, 590, 927]
    pos_small = [1808, 101, 868, 948, 947, 1346, 1401, 191, 2041,
                 1225, 956, 196, 211]
    pos_tiny = [1363, 709, 453, 1653, 1261, 1157, 1831, 1222, 902, 102,
                230, 128, 406, 1613, 1619, 1372]

    # ---- Features consistently HIGHER on normal (negative weight) ----
    # Chosen from the batch-1 report; f2013 removed because it was weak on both
    # batch 2 and batch 3.
    neg_medium = [1582, 1327, 1751, 573, 1793, 327, 1617, 1110]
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

    # Bias: v1 used +0.2 (threshold about midway between the class-mean logits) and was
    # balanced on three passes. Removing the five features lowered that midpoint by about
    # 0.4, so the bias is +0.6. Passes 7-9 confirmed the balance
    # (sensitivity 0.93 / 0.88 / 0.90, specificity 0.91 / 0.95 / 0.89).
    bias = 0.6
    return weight, bias
