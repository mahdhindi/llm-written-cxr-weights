# head_v11.py
import numpy as np
import math

def make_head():
    """Return (weight, bias): weight = 2,048 numbers for features 0..2047, bias = one float."""
    weight = np.zeros(2048)

    weight[1363] = 3.0
    weight[1808] = 1.5
    weight[101] = 1.0
    weight[1401] = 2.0
    weight[709] = 2.5
    weight[2007] = 0.8
    weight[1945] = 0.25
    weight[868] = 1.0
    weight[948] = 1.0
    weight[1346] = 1.5
    weight[453] = 3.0
    weight[947] = 1.0
    weight[1133] = 0.4
    weight[902] = 2.0
    weight[191] = 1.0
    weight[956] = 1.5
    weight[196] = 1.5
    weight[1261] = 2.0
    weight[406] = 1.5
    weight[230] = 3.0
    weight[1157] = 3.0
    weight[102] = 2.0

    # New broad, frequently active pneumonia evidence.
    weight[128] = 2.0
    weight[1372] = 2.0
    weight[60] = 1.5

    weight[1766] = -1.0
    weight[1582] = -0.3
    weight[1327] = -0.4
    weight[1751] = -0.3
    weight[327] = -0.6
    weight[186] = -0.6
    weight[1600] = -0.8
    weight[2043] = -0.6
    weight[811] = -0.5
    weight[573] = -0.25
    weight[439] = -0.5
    weight[243] = -0.5
    weight[1110] = -0.3
    weight[837] = -0.3
    weight[1439] = -0.7
    weight[1514] = -0.8

    bias = -1.5
    return weight, bias
