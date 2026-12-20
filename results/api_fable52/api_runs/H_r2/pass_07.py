# edit_v7.py
import numpy as np
import math

def edit(weight, bias):
    """weight: numpy array of the 2,048 current weights; bias: float. Return (new_weight, new_bias)."""
    # The 20 pneumonia-side features with separation >= 0.970 on the practice X-rays
    # (a subset of the pass-5 group), split into the same three loudness tiers.

    # Loud: mean on pneumonia images above about 0.85
    LOUD = [2004, 768, 1813, 1628]
    # Medium: mean on pneumonia images about 0.5 to 0.85
    MEDIUM = [789, 1739, 584, 2031, 242]
    # Quiet: mean on pneumonia images below about 0.5
    QUIET = [1764, 104, 1017, 820, 268, 339, 1902, 926, 269, 629, 1338]

    assert len(set(LOUD)) == 4 and len(set(MEDIUM)) == 5 and len(set(QUIET)) == 11
    assert len(set(LOUD) | set(MEDIUM) | set(QUIET)) == 20

    W_LOUD = 0.125     # same 1 : 2 : 3 ratio as pass 5, scaled by 2.5 for the narrower group
    W_MEDIUM = 0.250
    W_QUIET = 0.375
    NEW_BIAS = -1.8    # unchanged from pass 5 (class means about +0.57 / +2.96)

    new_weight = np.zeros_like(weight)
    for i in LOUD:
        new_weight[i] = W_LOUD
    for i in MEDIUM:
        new_weight[i] = W_MEDIUM
    for i in QUIET:
        new_weight[i] = W_QUIET
    new_bias = NEW_BIAS
    return new_weight, new_bias
