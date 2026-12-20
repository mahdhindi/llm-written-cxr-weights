# head_v3.py
import numpy as np
import math

def make_head():
    """Return (weight, bias): weight = 2,048 numbers for features 0..2047, bias = one float."""
    weight = np.zeros(2048)

    # Original pneumonia-associated features, retained after replication in PASS 2.
    weight[1363] = 3.00
    weight[1808] = 1.50
    weight[101] = 1.00
    weight[1401] = 2.00
    weight[2007] = 0.75
    weight[1945] = 0.25

    # Additional pneumonia-associated features with the same direction in both reports.
    weight[453] = 2.00
    weight[947] = 1.00
    weight[1133] = 0.40
    weight[902] = 2.00
    weight[868] = 1.00
    weight[948] = 0.75

    # Original normal-associated features.
    weight[1766] = -1.00
    weight[1582] = -0.30
    weight[1327] = -0.30
    weight[423] = -1.50
    weight[327] = -0.50
    weight[186] = -0.50

    # Additional normal-associated features, stable across both reports.
    weight[811] = -0.50
    weight[243] = -0.50
    weight[1751] = -0.30

    # Re-centred by hand after adding the new baseline contributions.
    bias = -1.70
    return weight, bias
