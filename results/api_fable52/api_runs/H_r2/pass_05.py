# edit_v5.py
import numpy as np
import math

def edit(weight, bias):
    """weight: numpy array of the 2,048 current weights; bias: float. Return (new_weight, new_bias)."""
    # Same 51 pneumonia-side features as pass 2 (separation >= 0.965), split into three loudness tiers.
    # Loud: mean activation on pneumonia images above about 0.85
    LOUD = [2004, 768, 1813, 1628, 2023, 167, 1457, 1708, 1549, 1842, 1867]
    # Medium: mean activation on pneumonia images about 0.5 to 0.85
    MEDIUM = [789, 1739, 584, 2031, 242, 1554, 438, 2028, 2024, 466, 1264, 1416, 1730]
    # Quiet: mean activation on pneumonia images below about 0.5
    QUIET = [
        1764, 104, 1017, 820, 268, 339, 1902, 926, 269, 629,
        1338, 829, 1259, 588, 402, 403, 1903, 1273, 1214, 695,
        1175, 227, 553, 1245, 846, 1768, 1508,
    ]
    assert len(set(LOUD)) == 11 and len(set(MEDIUM)) == 13 and len(set(QUIET)) == 27
    assert len(set(LOUD) | set(MEDIUM) | set(QUIET)) == 51

    W_LOUD = 0.05     # halved: stops 11 loud features carrying ~40% of the score
    W_MEDIUM = 0.10   # unchanged from pass 2
    W_QUIET = 0.15    # raised: gives the 27 quiet, equally good separators a fair say
    NEW_BIAS = -1.8   # unchanged from pass 2 (class means stay near +0.55 / +2.95)

    new_weight = np.zeros_like(weight)
    for i in LOUD:
        new_weight[i] = W_LOUD
    for i in MEDIUM:
        new_weight[i] = W_MEDIUM
    for i in QUIET:
        new_weight[i] = W_QUIET
    new_bias = NEW_BIAS
    return new_weight, new_bias
