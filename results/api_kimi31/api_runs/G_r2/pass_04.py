# head_v4.py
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

    # Broader pneumonia evidence, repeated across reports.
    weight[1653] = 2.00
    weight[1346] = 1.00
    weight[191] = 1.00
    weight[1261] = 2.00
    weight[1157] = 2.00
    weight[230] = 2.00
    weight[196] = 1.00
    weight[956] = 1.00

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

    # Additional normal evidence with modest, hand-set influences.
    weight[2043] = -0.50
    weight[1514] = -0.75
    weight[573] = -0.25
    weight[373] = -2.00

    # Raised to offset the additional normal-image baseline evidence.
    bias = -1.20
    return weight, bias
