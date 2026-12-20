# edit_v4.py
import numpy as np
import math

def edit(weight, bias):
    """weight: numpy array of the 2,048 current weights; bias: float. Return (new_weight, new_bias)."""
    # The 51 pneumonia-side features of pass 2 (separation >= 0.965), unchanged
    PNEUMONIA_GROUP = [
        2004, 1764, 768, 789, 1813, 1739, 104, 584, 1017, 1628,
        2031, 820, 268, 339, 1902, 926, 269, 629, 1338, 242,
        2023, 829, 167, 1259, 588, 1457, 1554, 438, 402, 2028,
        403, 2024, 1903, 1273, 1214, 1708, 1549, 695, 466, 1264,
        1842, 1416, 1175, 227, 1730, 553, 1245, 1867, 846, 1768,
        1508,
    ]
    # Dense normal-side features: separation <= 0.26 AND silent on <= 5% of images
    DENSE_NORMAL_GROUP = [
        1355, 853, 238, 1702, 155, 1426, 1738, 1908, 1423, 1953,
        1758, 79, 1299, 1623, 1096, 1875, 691, 1100, 1344, 1873,
    ]
    assert len(set(PNEUMONIA_GROUP)) == 51 and len(set(DENSE_NORMAL_GROUP)) == 20
    assert not (set(PNEUMONIA_GROUP) & set(DENSE_NORMAL_GROUP))

    W_PNEUMONIA = 0.10       # unchanged from pass 2
    W_DENSE_NORMAL = -0.25   # second voice: about 1.4 logits of class gap vs 2.4 for the pneumonia group
    NEW_BIAS = -0.5          # centres the class means (about -1.4 and +2.4) around logit 0

    new_weight = np.zeros_like(weight)
    for i in PNEUMONIA_GROUP:
        new_weight[i] = W_PNEUMONIA
    for i in DENSE_NORMAL_GROUP:
        new_weight[i] = W_DENSE_NORMAL
    new_bias = NEW_BIAS
    return new_weight, new_bias
