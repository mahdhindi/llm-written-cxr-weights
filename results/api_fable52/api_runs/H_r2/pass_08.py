# edit_v8.py
import numpy as np
import math

def edit(weight, bias):
    """weight: numpy array of the 2,048 current weights; bias: float. Return (new_weight, new_bias)."""
    # Pneumonia group: the 51 features with separation >= 0.965, in the three loudness tiers of pass 5.
    LOUD = [2004, 768, 1813, 1628, 2023, 167, 1457, 1708, 1549, 1842, 1867]
    MEDIUM = [789, 1739, 584, 2031, 242, 1554, 438, 2028, 2024, 466, 1264, 1416, 1730]
    QUIET = [
        1764, 104, 1017, 820, 268, 339, 1902, 926, 269, 629,
        1338, 829, 1259, 588, 402, 403, 1903, 1273, 1214, 695,
        1175, 227, 553, 1245, 846, 1768, 1508,
    ]
    # Neutral, always-active features: separation between 0.48 and 0.555 AND silent on <= 3% of images.
    # Their summed mean is about the same on both classes (about 3.2), so they act only as an
    # image-level "loudness" correction.
    NEUTRAL = [1774, 1518, 1615, 647, 797, 1958, 706, 1558, 843, 825, 919, 552]

    assert len(set(LOUD)) == 11 and len(set(MEDIUM)) == 13 and len(set(QUIET)) == 27
    assert len(set(LOUD) | set(MEDIUM) | set(QUIET)) == 51
    assert len(set(NEUTRAL)) == 12
    assert not (set(NEUTRAL) & (set(LOUD) | set(MEDIUM) | set(QUIET)))

    W_LOUD = 0.05       # unchanged from pass 5
    W_MEDIUM = 0.10     # unchanged from pass 5
    W_QUIET = 0.15      # unchanged from pass 5
    W_NEUTRAL = -0.25   # about -0.8 logits on a typical image of either class
    NEW_BIAS = -1.0     # pass-5 bias (-1.8) plus 0.8 to offset the neutral group's average

    new_weight = np.zeros_like(weight)
    for i in LOUD:
        new_weight[i] = W_LOUD
    for i in MEDIUM:
        new_weight[i] = W_MEDIUM
    for i in QUIET:
        new_weight[i] = W_QUIET
    for i in NEUTRAL:
        new_weight[i] = W_NEUTRAL
    new_bias = NEW_BIAS
    return new_weight, new_bias
