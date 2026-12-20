# head_v10.py
import numpy as np
import math

def make_head():
    """Return (weight, bias): weight = 2,048 numbers for features 0..2047, bias = one float."""
    weight = np.zeros(2048)

    # Strict selection rule applied to all three batch reports (passes 0, 2 and 6):
    #   normal-leaning   : separation <= 0.26 in every batch
    #   pneumonia-leaning: separation >= 0.74 in every batch
    #   silent on at most 40% of images in every batch.
    # This is exactly the overlap of the v4 and v7 feature sets (74 features).
    # Left out although it passes: f797 (values too small for any tier).
    # Tiers group features by typical activation size so each gets a comparable vote.

    # ---- Higher on NORMAL images (53 features) ----
    neg_large = [1582, 1751, 1327, 573, 1617, 837]
    neg_medium = [327, 186, 1600, 2043, 1766, 1777, 1439, 439,
                  1514, 672, 203, 1830, 1739, 243, 781, 811]
    neg_small = [423, 546, 1659, 373, 1260, 1368, 429, 1744,
                 1318, 587, 284, 1438, 903, 1209, 447, 545,
                 2022, 1951, 1081, 1501, 1417, 1024, 950, 1139, 670]
    neg_tiny = [1925, 1621, 764, 436, 506, 1302]

    # ---- Higher on PNEUMONIA images (21 features) ----
    pos_huge = [184]
    pos_large = [1133]
    pos_medium = [2007, 101, 1808, 868, 948, 947, 191]
    pos_small = [1363, 1401, 1346, 211, 196, 902, 956]
    pos_tiny = [1653, 453, 1261, 1350, 1903]

    # Side scales: chosen so each side supplies roughly half of the gap
    # between class-mean logits (about 4.2-4.4 logits each by hand sums on the
    # batch-1 and batch-3 means; raw gaps about 16 and 35). Same equal-say
    # design as v4.
    pos_scale = 0.27
    neg_scale = 0.12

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

    # Bias: about +0.6 centres the class means around zero for this feature
    # set; the further +0.6 is the same deliberate lean towards pneumonia as
    # in v4, to be reviewed before the final.
    bias = 1.2
    return weight, bias
