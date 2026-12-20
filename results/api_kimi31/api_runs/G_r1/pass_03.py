# head_v3.py
import numpy as np
import math

def make_head():
    """Return (weight, bias): weight = 2,048 numbers for features 0..2047, bias = one float."""
    weight = np.zeros(2048)

    # Positive evidence retained from PASS 1.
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

    # Additional consistently pneumonia-high features.
    weight[453] = 3.0
    weight[947] = 1.0
    weight[1133] = 0.4
    weight[902] = 2.0

    # Negative evidence retained from PASS 1.
    weight[1766] = -1.0
    weight[1582] = -0.3
    weight[1327] = -0.4
    weight[1751] = -0.3
    weight[327] = -0.6
    weight[186] = -0.6
    weight[1600] = -0.8
    weight[2043] = -0.6

    # Additional consistently normal-high features.
    weight[811] = -0.5
    weight[573] = -0.25
    weight[439] = -0.5

    bias = -1.3
    return weight, bias
