# edit_v1.py
import numpy as np
import math

def edit(weight, bias):
    """Correct clear feature/weight sign disagreements and recalibrate the threshold."""
    new_weight = weight.copy()
    new_bias = bias - 3.0

    # Stronger pneumonia-separating features whose trained weights have the wrong sign.
    flip_to_positive = [51, 520, 851, 947, 1363, 1611, 1876, 1935]
    for i in flip_to_positive:
        new_weight[i] = abs(weight[i])

    # Weaker sign disagreements: remove them rather than trusting them strongly.
    clear_mismatches = [
        205, 251, 659, 679, 752, 809, 1160, 1186, 1193,
        1298, 1346, 1402, 1476, 1667, 1774
    ]
    for i in clear_mismatches:
        new_weight[i] = 0.0

    return new_weight, new_bias
