# head_v5.py
import numpy as np


def make_head():
    """Return the 2,048 feature weights and the scalar bias."""
    weight = np.zeros(2048)

    # Pass 4 weights, with its factor of 0.5 already applied.
    weight[[1363, 453, 1653, 1401, 709, 1261, 1157, 1831, 1346,
            1222, 902]] = 1.0
    weight[[1808, 101, 868, 948, 947, 406, 191]] = 0.5
    weight[[2007, 1945, 1133]] = 0.25
    weight[184] = 0.03125

    weight[[1766, 423, 546, 1659, 1132, 373, 1260, 1318, 1368]] = -1.0
    weight[[327, 1600, 186, 1195, 2043, 1209, 672, 1777]] = -0.5
    weight[[1582, 1327, 1751, 573, 243, 811]] = -0.25

    bias = 0.5
    return weight, bias
