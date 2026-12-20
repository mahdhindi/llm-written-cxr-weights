# edit_v6.py
import numpy as np
import math

# Pneumonia-side "detector" features: separation >= 0.933 on the practice X-rays AND
# pneumonia mean at least 8x the normal mean (nearly off on normal images).
POS_DETECTORS = [
    269, 829, 402, 403, 466, 1264, 1245, 1801, 353, 954,
    1712, 983, 1684, 1585, 1837, 450, 1739, 1554, 1308, 831,
    799, 1500, 392, 680, 2045, 1025, 1430, 448, 963, 1681,
    1984, 264, 1084, 1495, 865, 861, 1651, 1689, 830, 786,
    859, 395, 233, 1675, 598, 727, 832, 1069, 92, 485,
    570, 1233, 613, 161, 81, 1741, 1401, 385, 993, 1759,
    369,
]

TRAINED_SHARE = 0.0     # trained weights removed (kept from pass 2)
DETECTOR_STEP = 0.10    # weight on each detector feature
NEW_BIAS = -1.0         # first guess at the decision point; logit + 1.0 = detector total
TEMPERATURE = 1.0       # no shrink, so the detector total can be read from the table


def edit(weight, bias):
    """weight: numpy array of the 2,048 current weights; bias: float. Return (new_weight, new_bias)."""
    new_weight = weight.copy() * TRAINED_SHARE

    for i in POS_DETECTORS:
        new_weight[i] = new_weight[i] + DETECTOR_STEP

    new_bias = NEW_BIAS

    new_weight = new_weight * TEMPERATURE
    new_bias = new_bias * TEMPERATURE
    return new_weight, new_bias
