# edit_v3.py
import math
import numpy as np

def edit(weight, bias):
    """Cap coefficient magnitudes and lower the log-odds by log(100)."""
    cap = math.sqrt(np.mean(np.square(weight, dtype=np.float64)))
    new_weight = np.clip(weight, -cap, cap)
    new_bias = bias - math.log(100.0)
    return new_weight, new_bias
