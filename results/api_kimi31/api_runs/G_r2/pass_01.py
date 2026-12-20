# head_v1.py
import numpy as np
import math

def make_head():
    """Return (weight, bias): weight = 2,048 numbers for features 0..2047, bias = one float."""
    weight = np.zeros(2048)

    # Features more active on pneumonia in PASS 0.
    weight[1363] = 3.00
    weight[1808] = 1.50
    weight[101] = 1.00
    weight[1401] = 2.00
    weight[2007] = 0.75
    weight[1945] = 0.25

    # Features more active on normal images in PASS 0.
    weight[1766] = -1.00
    weight[1582] = -0.30
    weight[1327] = -0.30
    weight[423] = -1.50
    weight[327] = -0.50
    weight[186] = -0.50

    # Hand-centred starting point for the P = 0.5 decision rule.
    bias = -0.70
    return weight, bias
