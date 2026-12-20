# head_v7.py
import numpy as np
import math

def make_head():
    """Return (weight, bias): weight = 2,048 numbers for features 0..2047, bias = one float."""
    weight = np.zeros(2048)

    # Established pneumonia-associated evidence.
    weight[1363] = 3.00
    weight[1808] = 1.50
    weight[101] = 1.00
    weight[1401] = 2.00
    weight[2007] = 0.75
    weight[1945] = 0.25
    weight[453] = 2.00
    weight[947] = 1.00
    weight[1133] = 0.40
    weight[902] = 2.00
    weight[868] = 1.00
    weight[948] = 0.75
    weight[1653] = 2.00
    weight[1346] = 1.00
    weight[191] = 1.00
    weight[1261] = 2.00
    weight[1157] = 2.00
    weight[230] = 2.00
    weight[196] = 1.00
    weight[956] = 1.00

    # Additional replicated pneumonia-associated evidence.
    weight[709] = 1.50
    weight[102] = 2.00
    weight[128] = 2.00
    weight[406] = 1.50
    weight[211] = 1.00
    weight[1222] = 2.00
    weight[2041] = 1.50
    weight[1372] = 1.50
    weight[1903] = 2.00
    weight[927] = 0.50
    weight[1316] = 1.50
    weight[1726] = 1.50
    weight[184] = 0.10

    # Established normal-associated evidence.
    weight[1766] = -1.00
    weight[1582] = -0.30
    weight[1327] = -0.30
    weight[423] = -1.50
    weight[327] = -0.50
    weight[186] = -0.50
    weight[811] = -0.50
    weight[243] = -0.50
    weight[1751] = -0.30
    weight[2043] = -0.50
    weight[1514] = -0.75
    weight[573] = -0.25
    weight[373] = -2.00

    # Additional replicated normal-associated evidence.
    weight[1318] = -2.00
    weight[1600] = -0.75
    weight[1439] = -0.75
    weight[837] = -0.30
    weight[1617] = -0.30
    weight[478] = -1.50
    weight[2022] = -1.50
    weight[1260] = -1.50

    bias = -1.20
    return weight, bias
