# head_v3.py
import numpy as np


def make_head():
    """Return the 2,048 feature weights and the scalar bias."""
    weight = np.zeros(2048)

    # Head used in passes 1 and 2.
    weight[[1363, 1808, 101, 453, 1653, 1401, 709, 868,
            1261, 1157, 948, 1346, 1831, 947]] = 1.0
    weight[[2007, 1945, 1133]] = 0.5
    weight[[1766, 423, 546, 1659, 1132, 373, 1260, 1195,
            1368, 429, 1744, 1318]] = -1.0
    weight[[1582, 1327, 1751, 327, 1600, 186, 1777, 2043, 883]] = -0.5

    # Additional features supported by both batch reports.
    weight[[1222, 1538, 902, 406, 128, 191, 196, 211, 1619]] = 1.0
    weight[[1209, 672, 203, 1830, 243, 811]] = -0.5

    bias = 0.0
    return weight, bias
