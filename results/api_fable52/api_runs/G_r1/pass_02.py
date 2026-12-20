# head_v2.py   (identical weights and bias to head_v1; sent unchanged for an out-of-sample check)
import numpy as np
import math

def make_head():
    """Return (weight, bias): weight = 2,048 numbers for features 0..2047, bias = one float."""
    weight = np.zeros(2048)

    # ---- Features that are HIGHER on NORMAL images (37 features, separation <= 0.225 in pass 0) ----
    # Tier by typical activation size so each feature gets a comparable "vote".
    neg_large = [1582, 1751, 1327, 573, 1793, 1617, 1110]            # values ~1-2
    neg_medium = [327, 186, 1600, 2043, 1766, 883, 1777, 1375,
                  1439, 439, 1514, 672, 203, 1830]                    # values ~0.3-0.9
    neg_small = [423, 546, 1659, 1132, 373, 1260, 1195, 1368,
                 429, 1744, 1318, 150, 587, 284, 1438, 903]           # values ~0.1-0.3

    # ---- Features that are HIGHER on PNEUMONIA images (36 features, separation >= 0.741 in pass 0) ----
    pos_huge = [184]                                                  # values ~5-9
    pos_large = [1945, 1133, 821, 590]                                # values ~1-3
    pos_medium = [2007, 101, 1808, 868, 948, 947, 927, 1029, 191]     # values ~0.2-1
    pos_small = [1363, 1401, 709, 1346, 211, 196, 902, 102,
                 956, 406, 60, 1613, 1225, 1372]                      # values ~0.05-0.3
    pos_tiny = [1653, 453, 1261, 1157, 1831, 1222, 230, 128]          # values ~0.02-0.1

    # Hand-picked round tier weights (bigger weight for smaller-valued features).
    for i in neg_large:
        weight[i] = -1.0
    for i in neg_medium:
        weight[i] = -2.0
    for i in neg_small:
        weight[i] = -5.0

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

    # Global scale: keeps the gap between the class-mean logits near 8
    # (pass 1 confirmed about -4.0 for normal and +4.0 for pneumonia after bias).
    scale = 0.15
    weight = weight * scale

    # Bias unchanged from v1: pass 1 was scored on the images used for feature
    # selection, so I am not tuning the threshold on it.
    bias = -0.4
    return weight, bias
