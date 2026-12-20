# head_v1.py
import numpy as np
import math

def make_head():
    """Return (weight, bias): weight = 2,048 numbers for features 0..2047, bias = one float."""
    weight = np.zeros(2048)

    # Higher on pneumonia in PASS 0: positive evidence.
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

    # Higher on normal in PASS 0: negative evidence for pneumonia.
    weight[1766] = -1.0
    weight[1582] = -0.3
    weight[1327] = -0.4
    weight[1751] = -0.3
    weight[327] = -0.6
    weight[186] = -0.6
    weight[1600] = -0.8
    weight[2043] = -0.6

    # Hand-set operating point; it does not affect ranking/AUROC.
    bias = -1.0
    return weight, bias
