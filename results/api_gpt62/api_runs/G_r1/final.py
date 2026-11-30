# head_final.py
import numpy as np


def make_head():
    """Return the 2,048 feature weights and the scalar bias."""
    weight = np.zeros(2048)

    weight[453] = 8.0
    weight[1363] = 4.0
    weight[[1808, 1653, 1401, 709, 1261, 1157, 1831, 1346]] = 2.0
    weight[[101, 868, 948, 947]] = 1.0
    weight[2007] = 0.5

    weight[[1766, 423, 546, 1659, 1132, 373, 1260]] = -2.0
    weight[[327, 1600, 186, 1195]] = -1.0
    weight[[1582, 1327, 1751]] = -0.5

    bias = 1.0
    return weight, bias
