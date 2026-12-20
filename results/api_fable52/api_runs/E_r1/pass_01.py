# edit_v1.py
import numpy as np
import math

def edit(weight, bias):
    """weight: numpy array of the 2,048 current weights; bias: float. Return (new_weight, new_bias)."""
    new_weight = weight.copy()

    # PASS 0: the classes separate at logit ~ +7 (P ~ 0.999), not at logit 0.
    # 68 of 118 normals sit above P = 0.5, but only ~10 sit above logit 7,
    # and only ~10 of 188 pneumonia images sit below it.
    # Move the decision point there by lowering the bias by a round 7.0.
    # Weights are untouched, so the ranking (AUROC) is unchanged.
    new_bias = bias - 7.0

    return new_weight, new_bias
