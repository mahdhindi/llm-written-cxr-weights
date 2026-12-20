# edit_v2.py
import numpy as np
import math

def edit(weight, bias):
    """Clip only unusually large weights, retaining the Pass 1 calibration."""
    new_weight = np.clip(weight, -0.00625, 0.00625)
    new_bias = bias
    return new_weight, new_bias
