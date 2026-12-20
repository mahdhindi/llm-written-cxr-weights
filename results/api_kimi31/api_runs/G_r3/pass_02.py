# head_v2.py
# PRACTICE PASS 2
import numpy as np
import math

def make_head():
    """Return (weight, bias): weight = 2,048 numbers for features 0..2047, bias = one float."""
    weight = np.zeros(2048)

    # Unchanged pneumonia-positive evidence from head_v1.
    weight[1363] = 4.0
    weight[1808] = 2.0
    weight[101] = 1.5
    weight[1401] = 3.0
    weight[2007] = 1.0
    weight[1945] = 0.4
    weight[184] = 0.1
    weight[1133] = 0.5

    # Unchanged normal-associated evidence from head_v1.
    weight[1766] = -2.0
    weight[1582] = -0.5
    weight[1327] = -0.6
    weight[1751] = -0.5
    weight[327] = -0.8
    weight[1659] = -4.0
    weight[423] = -2.0
    weight[546] = -4.0

    bias = -0.5
    return weight, bias
