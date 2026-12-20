# edit_v2.py
import numpy as np
import math

def edit(weight, bias):
    """weight: numpy array of the 2,048 current weights; bias: float. Return (new_weight, new_bias)."""
    # Diagnostic: use only the sharpest normal-side features
    # (separation <= 0.150 in the feature report), all with one hand-chosen negative weight.
    top_normal_features = [
        136, 1385, 499, 1249, 1399, 1808, 1171, 384, 1878, 73,
        781, 712, 1823, 1894, 565, 1269, 811, 1631, 1044, 97,
        415, 1633, 573, 899, 460, 1722, 114, 1805, 1746, 1000,
        1608, 988, 2034, 249, 672, 296, 1155, 793, 41, 571,
        500, 623, 169, 1048, 856, 822, 1139, 1085, 1635, 1929,
        1996, 801, 1151, 1295, 1776, 1336, 2012, 437, 985, 1869,
        1826, 637, 1888, 973, 394, 407, 1471, 582, 155, 1897,
        608, 1707, 1626, 922, 1439, 1373, 1332, 331, 67, 740,
        2001, 1525, 621, 1738, 1379, 177, 376, 2006, 1892, 1268,
        315, 1442, 1037, 1059, 1419, 1792,
    ]
    assert len(top_normal_features) == 96
    assert len(set(top_normal_features)) == 96

    W_NORMAL = -0.10   # one equal, hand-chosen weight; same size as pass 1 so the groups can be combined later
    NEW_BIAS = 1.0     # hand-chosen: pneumonia images have these features near zero, so they sit just above 0.5

    new_weight = np.zeros_like(weight)   # everything else switched off for this test
    for i in top_normal_features:
        new_weight[i] = W_NORMAL

    new_bias = NEW_BIAS
    return new_weight, new_bias
