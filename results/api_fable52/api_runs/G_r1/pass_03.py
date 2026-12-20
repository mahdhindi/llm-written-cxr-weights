# head_v3.py
import numpy as np
import math

def make_head():
    """Return (weight, bias): weight = 2,048 numbers for features 0..2047, bias = one float."""
    weight = np.zeros(2048)

    # Selection rule (applied by reading the pass-0/1 report and the pass-2 report):
    #   normal-leaning   : separation <= 0.26 in BOTH batches
    #   pneumonia-leaning: separation >= 0.74 in BOTH batches
    #   and silent on at most 40% of images in both batches.
    # Tiers group features by typical activation size so each gets a comparable vote.

    # ---- Higher on NORMAL images (65 features) ----
    neg_large = [1582, 1751, 1327, 573, 1617,                         # kept from v1
                 837]                                                 # new
    neg_medium = [327, 186, 1600, 2043, 1766, 1777, 1439, 439,
                  1514, 672, 203, 1830,                               # kept from v1
                  1739, 243, 781, 1134, 811, 1482]                    # new
    neg_small = [423, 546, 1659, 1132, 373, 1260, 1368, 429,
                 1744, 1318, 150, 587, 284, 1438, 903,                # kept from v1
                 1209, 447, 545, 2022, 1951, 1081, 491, 1501,
                 1417, 1024, 950, 137, 1139, 874, 670, 338]           # new
    neg_tiny = [1925, 62, 1708, 1621, 764, 1471, 436, 506,
                379, 1302]                                            # new

    # ---- Higher on PNEUMONIA images (30 features) ----
    pos_huge = [184]
    pos_large = [1945, 1133, 590]
    pos_medium = [2007, 101, 1808, 868, 948, 947, 191]
    pos_small = [1363, 1401, 709, 1346, 211, 196, 902, 956, 406,      # kept from v1
                 1316]                                                # new
    pos_tiny = [1653, 453, 1261, 1831, 1222, 128,                     # kept from v1
                1619, 1350, 1903]                                     # new

    # Hand-picked round tier weights (same values as v1; bigger weight for smaller-valued features).
    for i in neg_large:
        weight[i] = -1.0
    for i in neg_medium:
        weight[i] = -2.0
    for i in neg_small:
        weight[i] = -5.0
    for i in neg_tiny:
        weight[i] = -10.0

    for i in pos_huge:
        weight[i] = 0.25
    for i in pos_large:
        weight[i] = 1.0
    for i in pos_medium:
        weight[i] = 2.0
    for i in pos_small:
        weight[i] = 5.0
    for i in pos_tiny:
        weight[i] = 10.0

    # Global scale: more features than v1, so 0.12 (was 0.15) keeps the gap
    # between class-mean logits near 8.
    scale = 0.12
    weight = weight * scale

    # Bias: about +3.2 would centre the class means at -4 / +4. I add +0.6 on
    # purpose because pass 2 (out-of-sample) showed many pneumonia images just
    # below 0.5 and almost no normal images there.
    bias = 3.8
    return weight, bias
