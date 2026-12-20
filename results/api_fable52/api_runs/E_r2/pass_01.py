# edit_v1.py
import numpy as np
import math

def edit(weight, bias):
    """weight: numpy array of the 2,048 current weights; bias: float. Return (new_weight, new_bias)."""
    new_weight = weight.copy()

    # Bias-only correction.
    # PASS 0: all pneumonia images and 58% of normal images are above P = 0.5.
    # In logit terms, pneumonia images sit mostly at >= +7, and a large group of
    # normal images sits at +4..+8. Lowering the bias by 7.0 puts the 0.5 decision
    # point between the two groups. Ranking (AUROC) is unchanged by construction.
    new_bias = bias - 7.0

    return new_weight, new_bias
