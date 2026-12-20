# edit_final.py
import numpy as np
import math

def edit(weight, bias):
    """weight: numpy array of the 2,048 current weights; bias: float. Return (new_weight, new_bias)."""
    # FINAL = the pass-5 head.
    # Pneumonia group: the 51 features with separation >= 0.965 on the practice X-rays,
    # split into three tiers by how loud they are (mean activation on pneumonia images),
    # so that a few loud features do not dominate the score.

    # Loud: mean on pneumonia images above about 0.85
    LOUD = [2004, 768, 1813, 1628, 2023, 167, 1457, 1708, 1549, 1842, 1867]
    # Medium: mean on pneumonia images about 0.5 to 0.85
    MEDIUM = [789, 1739, 584, 2031, 242, 1554, 438, 2028, 2024, 466, 1264, 1416, 1730]
    # Quiet: mean on pneumonia images below about 0.5
    QUIET = [
        1764, 104, 1017, 820, 268, 339, 1902, 926, 269, 629,
        1338, 829, 1259, 588, 402, 403, 1903, 1273, 1214, 695,
        1175, 227, 553, 1245, 846, 1768, 1508,
    ]
    assert len(set(LOUD)) == 11 and len(set(MEDIUM)) == 13 and len(set(QUIET)) == 27
    assert len(set(LOUD) | set(MEDIUM) | set(QUIET)) == 51

    W_LOUD = 0.05     # hand-set tiers in a 1 : 2 : 3 ratio
    W_MEDIUM = 0.10
    W_QUIET = 0.15
    NEW_BIAS = -1.8   # centres the class means (about +0.55 normal, +2.95 pneumonia) around logit 0

    new_weight = np.zeros_like(weight)   # all other trained weights are dropped
    for i in LOUD:
        new_weight[i] = W_LOUD
    for i in MEDIUM:
        new_weight[i] = W_MEDIUM
    for i in QUIET:
        new_weight[i] = W_QUIET
    new_bias = NEW_BIAS
    return new_weight, new_bias
