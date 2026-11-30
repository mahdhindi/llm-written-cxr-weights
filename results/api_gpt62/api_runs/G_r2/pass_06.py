# head_v6.py
import numpy as np

def make_head():
    """Return the 2,048 feature weights and the scalar bias."""
    weight = np.zeros(2048)

    # Four features given more influence than in PASS 5.
    weight[[1363, 453]] = 8.0
    weight[1808] = 2.0
    weight[1766] = -4.0

    # Remaining pneumonia-associated features, unchanged.
    weight[[1653, 1401, 709, 1261, 1157, 1831, 1222, 902, 128]] = 2.0
    weight[[101, 868, 948, 1346, 947, 406, 191]] = 1.0
    weight[[2007, 1133]] = 0.5
    weight[1945] = 0.25
    weight[184] = 0.125

    # Remaining normal-associated features, unchanged.
    weight[[423, 546, 1659, 1132, 373, 1260, 1318, 1368]] = -2.0
    weight[[327, 186, 1600, 1195, 1777, 2043, 883, 1209, 672]] = -1.0
    weight[[1582, 1327, 1751, 811, 243]] = -0.5
    weight[573] = -0.25

    bias = 2.5
    return weight, bias
