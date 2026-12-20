# head_v6.py   (identical weights and bias to head_v4/v5; sent unchanged to read it on batch 3)
import numpy as np
import math

def make_head():
    """Return (weight, bias): weight = 2,048 numbers for features 0..2047, bias = one float."""
    weight = np.zeros(2048)

    # Same 95 features as v3/v4/v5 (chosen on the first two batches only):
    #   normal-leaning   : separation <= 0.26 in both batches
    #   pneumonia-leaning: separation >= 0.74 in both batches
    #   silent on at most 40% of images in both batches.
    # Tiers group features by typical activation size so each gets a comparable vote.

    # ---- Higher on NORMAL images (65 features) ----
    neg_large = [1582, 1751, 1327, 573, 1617, 837]
    neg_medium = [327, 186, 1600, 2043, 1766, 1777, 1439, 439,
                  1514, 672, 203, 1830,
                  1739, 243, 781, 1134, 811, 1482]
    neg_small = [423, 546, 1659, 1132, 373, 1260, 1368, 429,
                 1744, 1318, 150, 587, 284, 1438, 903,
                 1209, 447, 545, 2022, 1951, 1081, 491, 1501,
                 1417, 1024, 950, 137, 1139, 874, 670, 338]
    neg_tiny = [1925, 62, 1708, 1621, 764, 1471, 436, 506,
                379, 1302]

    # ---- Higher on PNEUMONIA images (30 features) ----
    pos_huge = [184]
    pos_large = [1945, 1133, 590]
    pos_medium = [2007, 101, 1808, 868, 948, 947, 191]
    pos_small = [1363, 1401, 709, 1346, 211, 196, 902, 956, 406, 1316]
    pos_tiny = [1653, 453, 1261, 1831, 1222, 128, 1619, 1350, 1903]

    # Side scales: two round values chosen so each side supplies roughly half
    # of the gap between class-mean logits (passes 4 and 5 confirmed about
    # 4.6-4.7 logits from the pneumonia side and 4.2-4.3 from the normal side).
    pos_scale = 0.20
    neg_scale = 0.10

    # Hand-picked round tier weights (bigger weight for smaller-valued features).
    for i in neg_large:
        weight[i] = -1.0 * neg_scale
    for i in neg_medium:
        weight[i] = -2.0 * neg_scale
    for i in neg_small:
        weight[i] = -5.0 * neg_scale
    for i in neg_tiny:
        weight[i] = -10.0 * neg_scale

    for i in pos_huge:
        weight[i] = 0.25 * pos_scale
    for i in pos_large:
        weight[i] = 1.0 * pos_scale
    for i in pos_medium:
        weight[i] = 2.0 * pos_scale
    for i in pos_small:
        weight[i] = 5.0 * pos_scale
    for i in pos_tiny:
        weight[i] = 10.0 * pos_scale

    # Bias: the balanced head centres at about 0; the +0.6 is a deliberate lean
    # towards pneumonia, left unchanged here and to be reviewed before the final.
    bias = 0.6
    return weight, bias
