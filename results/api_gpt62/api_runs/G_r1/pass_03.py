# head_v3.py
import numpy as np


def make_head():
    """Return the 2,048 feature weights and the scalar bias."""
    weight = np.zeros(2048)

    # Pass 2 baseline.
    weight[[1363, 453, 1653, 1401, 709, 1261, 1157, 1831, 1346]] = 2.0
    weight[[1808, 101, 868, 948, 947]] = 1.0
    weight[2007] = 0.5
    weight[[1766, 423, 546, 1659, 1132, 373, 1260]] = -2.0
    weight[[327, 1600, 186, 1195]] = -1.0
    weight[[1582, 1327, 1751]] = -0.5

    # Additional features higher on pneumonia images.
    weight[[1222, 902]] = 2.0
    weight[[406, 191]] = 1.0
    weight[[1945, 1133]] = 0.5
    weight[184] = 0.0625

    # Additional features higher on normal images.
    weight[[1318, 1368]] = -2.0
    weight[[2043, 1209, 672, 1777]] = -1.0
    weight[[573, 243, 811]] = -0.5

    bias = 2.0
    return 0.5 * weight, 0.5 * bias
