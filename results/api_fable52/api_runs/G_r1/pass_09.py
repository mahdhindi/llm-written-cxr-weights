# head_v9.py
import numpy as np
import math

def make_head():
    """Return (weight, bias): weight = 2,048 numbers for features 0..2047, bias = one float."""
    weight = np.zeros(2048)

    # Looser selection rule, applied to batch 1 (pass-0 report) and batch 2
    # (pass-8 report) so that batch 3 is held out for this feature set:
    #   normal-leaning   : separation <= 0.30 in both reports
    #   pneumonia-leaning: separation >= 0.70 in both reports
    #   silent on at most 40% of images in both reports.
    # Left out although they pass: f797, f1923, f337, f564 (values too small for any tier).
    # Tiers group features by typical activation size so each gets a comparable vote.
    # Size bands (normal-class mean for normal-leaning features):
    #   large >= 1.0 ; medium 0.35-1.0 ; small 0.12-0.35 ; tiny < 0.12.

    # ---- Higher on NORMAL images (112 features) ----
    neg_large = [1582, 1751, 1327, 573, 1617, 837,                    # as in v4
                 1793, 1110]                                          # added
    neg_medium = [327, 186, 1600, 2043, 1766, 1777, 1439, 439,
                  1514, 672, 203, 1830, 1739, 243, 781, 1134,
                  811, 1482,                                          # as in v4
                  1590, 1375, 771, 1992, 1288, 1146, 1771, 1517,
                  84, 511]                                            # added
    neg_small = [423, 546, 1659, 1132, 373, 1260, 1368, 429,
                 1744, 1318, 150, 587, 284, 1438, 903, 1209,
                 447, 545, 2022, 1951, 1081, 491, 1501, 1417,
                 1024, 950, 137, 1139, 874, 670, 338,                 # as in v4
                 1929, 633, 1823, 474, 530, 836, 637, 1006,
                 1879, 1813, 368, 1195, 1494, 1937, 1382, 78,
                 1746, 1999, 567, 544, 854]                           # added
    neg_tiny = [1925, 62, 1708, 1621, 764, 1471, 436, 506,
                379, 1302,                                            # as in v4
                465, 1279, 798, 450, 116, 963, 1792, 1383,
                1899, 1986, 646, 844, 144, 68]                        # added

    # ---- Higher on PNEUMONIA images (56 features) ----
    pos_huge = [184]
    pos_large = [1945, 1133, 590,                                     # as in v4
                 821]                                                 # added
    pos_medium = [2007, 101, 1808, 868, 948, 947, 191,                # as in v4
                  927]                                                # added
    pos_small = [1363, 1401, 709, 1346, 211, 196, 902, 956,
                 406, 1316,                                           # as in v4
                 102, 1613, 1225, 1372, 1424, 98, 1000, 1329]         # added
    pos_tiny = [1653, 453, 1261, 1831, 1222, 128, 1619, 1350,
                1903,                                                 # as in v4
                1157, 230, 1946, 431, 1259, 1481, 2024, 1387,
                27, 29, 1473, 1664, 1538, 1735, 1859, 1328]           # added

    # Side scales: chosen so each side supplies roughly half of the gap
    # between class-mean logits (about 4.3-4.4 logits each by hand sums on
    # the pass-8 means; raw gaps about 43 and 67). Same equal-say design as v4.
    pos_scale = 0.10
    neg_scale = 0.065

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

    # Bias: about +1.25 centres the class means around zero for this feature
    # set; the further +0.6 is the same deliberate lean towards pneumonia as in v4.
    bias = 1.85
    return weight, bias
