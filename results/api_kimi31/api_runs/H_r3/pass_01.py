# edit_v1.py
import numpy as np
import math

def edit(weight, bias):
    """Zero clear sign disagreements and lower the decision threshold bias."""
    new_weight = weight.copy()

    # Features whose practice separation and class means indicate the
    # opposite direction to their trained weight.
    disagreements = [
        51, 205, 251, 391, 520, 809, 851, 947, 1186, 1298,
        1346, 1363, 1558, 1611, 1615, 1667, 1774, 1876, 1958,
        # Weak normal-direction features with small positive weights.
        659, 679, 752, 920, 1193, 1402
    ]
    new_weight[disagreements] = 0.0

    # Calibration only: does not change ranking/AUROC.
    new_bias = bias - 3.0
    return new_weight, new_bias
