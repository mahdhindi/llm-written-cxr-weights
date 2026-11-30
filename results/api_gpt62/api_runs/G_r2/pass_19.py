# head_v19.py
import numpy as np

def make_head():
    """Return the 2,048 feature weights and the scalar bias."""
    weight = np.zeros(2048)

    # The 81 feature weights used in passes 15 through 17.
    weight[[1363, 453, 397, 334, 337, 1835]] = 8.0
    weight[[797, 1473, 431, 1903, 564, 1175, 1183, 1923, 654, 1101]] = 4.0
    weight[[1808, 1653, 1401, 709, 1261, 1157, 1831, 1222, 902, 128]] = 2.0
    weight[[2024, 1538, 196, 1316, 1619, 211, 1481, 1350]] = 2.0
    weight[[101, 868, 948, 1346, 947, 406, 191]] = 1.0
    weight[[2007, 1133]] = 0.5
    weight[1945] = 0.25
    weight[184] = 0.125

    weight[[359, 500, 984, 1630]] = -8.0
    weight[1766] = -4.0
    weight[[423, 546, 1659, 1132, 373, 1260, 1318, 1368]] = -2.0
    weight[[447, 436, 854, 903, 1139, 1951, 284, 567]] = -2.0
    weight[[327, 186, 1600, 1195, 1777, 2043, 883, 1209, 672]] = -1.0
    weight[[1582, 1327, 1751, 811, 243]] = -0.5
    weight[573] = -0.25

    # Eight features under comparison, unchanged from PASS 18.
    weight[[821, 590]] = 0.5
    weight[[2041, 1225]] = 1.0
    weight[[150, 781, 1134, 1439]] = -1.0

    bias = -0.5
    return weight, bias
