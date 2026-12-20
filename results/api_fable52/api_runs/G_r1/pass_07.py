# head_v7.py
import numpy as np
import math

def make_head():
    """Return (weight, bias): weight = 2,048 numbers for features 0..2047, bias = one float."""
    weight = np.zeros(2048)

    # Same selection rule as v3/v4, applied to a different pair of batches
    # (batch 1 = pass-0 report, batch 3 = pass-6 report), so that batch 2 is
    # held out for this feature set:
    #   normal-leaning   : separation <= 0.26 in both batches
    #   pneumonia-leaning: separation >= 0.74 in both batches
    #   silent on at most 40% of images in both batches.
    # Tiers group features by typical activation size so each gets a comparable vote.

    # ---- Higher on NORMAL images (66 features) ----
    neg_large = [1582, 1751, 1327, 573, 1617, 837,                    # as in v4
                 1793, 1110]                                          # added
    neg_medium = [327, 186, 1600, 2043, 1766, 1777, 1439, 439,
                  1514, 672, 203, 1830, 1739, 243, 781, 811,          # as in v4
                  883, 1375, 1517, 1590]                              # added
    neg_small = [423, 546, 1659, 373, 1260, 1368, 429, 1744,
                 1318, 587, 284, 1438, 903, 1209, 447, 545,
                 2022, 1951, 1081, 1501, 1417, 1024, 950, 1139, 670,  # as in v4
                 1195, 1382, 478, 1996, 1714, 1494]                   # added
    neg_tiny = [1925, 1621, 764, 436, 506, 1302,                      # as in v4
                465]                                                  # added

    # ---- Higher on PNEUMONIA images (24 features) ----
    pos_huge = [184]
    pos_large = [1133]
    pos_medium = [2007, 101, 1808, 868, 948, 947, 191]
    pos_small = [1363, 1401, 1346, 211, 196, 902, 956,                # as in v4
                 102]                                                 # added
    pos_tiny = [1653, 453, 1261, 1350, 1903,                          # as in v4
                1157, 230]                                            # added

    # Side scales: two round values chosen so each side supplies roughly half
    # of the gap between class-mean logits (about 4.3-4.6 logits each by hand
    # sums on batches 1 and 3). The pneumonia side has fewer features than in
    # v4, so its scale is 0.25 instead of 0.20.
    pos_scale = 0.25
    neg_scale = 0.10

    # Hand-picked round tier weights (unchanged; bigger weight for smaller-valued features).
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

    # Bias: about +0.8 centres the class means around zero for this feature
    # set; the further +0.6 is the same deliberate lean towards pneumonia as in v4.
    bias = 1.4
    return weight, bias
