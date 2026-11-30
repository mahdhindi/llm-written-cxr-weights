# head_v9.py
import numpy as np

def make_head():
    """Return the 2,048 feature weights and the scalar bias."""
    weight = np.zeros(2048)

    # PASS 8 head, unchanged.
    weight[[1363, 453]] = 8.0
    weight[[1808, 1653, 1401, 709, 1261, 1157, 1831, 1222, 902, 128]] = 2.0
    weight[[101, 868, 948, 1346, 947, 406, 191]] = 1.0
    weight[[2007, 1133]] = 0.5
    weight[1945] = 0.25
    weight[184] = 0.125

    weight[1766] = -4.0
    weight[[423, 546, 1659, 1132, 373, 1260, 1318, 1368]] = -2.0
    weight[[327, 186, 1600, 1195, 1777, 2043, 883, 1209, 672]] = -1.0
    weight[[1582, 1327, 1751, 811, 243]] = -0.5
    weight[573] = -0.25

    # New, often-silent features; one fixed magnitude in both directions.
    weight[[397, 334, 337, 1835]] = 8.0
    weight[[359, 500, 984, 1630]] = -8.0

    bias = 1.5
    return weight, bias
