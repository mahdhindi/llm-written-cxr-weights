# head_v10.py
# PRACTICE PASS 10
import numpy as np
import math

def make_head():
    """Return (weight, bias): weight = 2,048 numbers for features 0..2047, bias = one float."""
    weight = np.zeros(2048)

    # Core pneumonia-positive evidence.
    weight[1363] = 4.0
    weight[1808] = 2.0
    weight[101] = 1.5
    weight[1401] = 3.0
    weight[2007] = 1.0
    weight[1945] = 0.4
    weight[184] = 0.1
    weight[1133] = 0.5
    weight[453] = 6.0
    weight[1653] = 5.0
    weight[947] = 1.5
    weight[902] = 3.0
    weight[1346] = 2.0
    weight[868] = 1.5
    weight[948] = 1.0
    weight[191] = 1.5
    weight[196] = 3.0
    weight[230] = 5.0
    weight[211] = 3.0
    weight[1261] = 5.0

    # New positive evidence with persistent class direction.
    weight[1350] = 3.0
    weight[1157] = 4.0
    weight[1259] = 4.0
    weight[479] = 3.0
    weight[102] = 2.0
    weight[956] = 1.5
    weight[406] = 2.0
    weight[1372] = 2.0

    # Core normal-associated evidence.
    weight[1766] = -2.0
    weight[1582] = -0.5
    weight[1327] = -0.6
    weight[1751] = -0.5
    weight[327] = -0.8
    weight[1659] = -4.0
    weight[423] = -2.0
    weight[546] = -4.0
    weight[2043] = -1.0
    weight[1439] = -1.2
    weight[1600] = -1.2
    weight[186] = -1.0
    weight[1318] = -4.0
    weight[1132] = -4.0
    weight[573] = -0.4
    weight[1514] = -1.2
    weight[837] = -0.5
    weight[672] = -1.2
    weight[243] = -0.8
    weight[203] = -1.5

    # New negative evidence with persistent class direction.
    weight[373] = -3.0
    weight[1195] = -1.5
    weight[1777] = -1.0
    weight[1209] = -1.5
    weight[1617] = -0.4
    weight[1110] = -0.4
    weight[1438] = -1.5
    weight[429] = -2.0

    bias = -0.8
    return weight, bias
