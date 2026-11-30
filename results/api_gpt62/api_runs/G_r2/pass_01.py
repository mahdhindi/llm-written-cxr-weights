# head_v1.py
import numpy as np

def make_head():
    """Return the 2,048 feature weights and the scalar bias."""
    weight = np.zeros(2048)

    # Higher on pneumonia in PASS 0.
    weight[[1363, 453, 1653, 1401, 709, 1261, 1157, 1831]] = 2.0
    weight[[1808, 101, 868, 948, 1346, 947]] = 1.0
    weight[2007] = 0.5
    weight[1945] = 0.25

    # Higher on normal in PASS 0. Emphasize f1766 and retain smaller signals.
    weight[[1766, 423, 546, 1659, 1132, 373, 1260]] = -2.0
    weight[[327, 186, 1600, 1195, 1777, 2043, 883]] = -1.0
    weight[[1582, 1327, 1751]] = -0.5

    bias = 1.0
    return weight, bias
