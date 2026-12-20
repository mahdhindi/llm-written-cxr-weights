# edit_v2.py
import numpy as np
import math

def edit(weight, bias):
    """weight: numpy array of the 2,048 current weights; bias: float. Return (new_weight, new_bias)."""
    # Same 51 pneumonia-side features as pass 1 (separation >= 0.965 on the practice X-rays)
    PNEUMONIA_GROUP = [
        2004, 1764, 768, 789, 1813, 1739, 104, 584, 1017, 1628,
        2031, 820, 268, 339, 1902, 926, 269, 629, 1338, 242,
        2023, 829, 167, 1259, 588, 1457, 1554, 438, 402, 2028,
        403, 2024, 1903, 1273, 1214, 1708, 1549, 695, 466, 1264,
        1842, 1416, 1175, 227, 1730, 553, 1245, 1867, 846, 1768,
        1508,
    ]
    assert len(set(PNEUMONIA_GROUP)) == 51

    W_PNEUMONIA = 0.10   # unchanged from pass 1
    NEW_BIAS = -1.8      # centres the two class means (about +0.6 and +3.0) around logit 0

    new_weight = np.zeros_like(weight)   # normal group removed for this ablation
    for i in PNEUMONIA_GROUP:
        new_weight[i] = W_PNEUMONIA
    new_bias = NEW_BIAS
    return new_weight, new_bias
