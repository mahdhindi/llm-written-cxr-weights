# edit_v1.py
import numpy as np
import math

def edit(weight, bias):
    """Remove clear weight/separation sign conflicts and recalibrate the threshold."""
    new_weight = weight.copy()

    # Negative weights despite separation toward pneumonia.
    pneumonia_direction_conflicts = [
        51, 1935, 1876, 1363, 851, 947, 520, 1611,
        1667, 1476, 809, 1346, 1298, 205, 1774, 251
    ]

    # Positive weights despite separation toward normal.
    normal_direction_conflicts = [
        920, 1160, 752, 659, 1193, 679, 1402
    ]

    for i in pneumonia_direction_conflicts + normal_direction_conflicts:
        new_weight[i] = 0.0

    # Threshold-only calibration; ranking is unchanged by this shift.
    new_bias = bias - 4.0
    return new_weight, new_bias
