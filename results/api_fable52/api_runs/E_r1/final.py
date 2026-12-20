# edit_final.py
import numpy as np
import math

def edit(weight, bias):
    """weight: numpy array of the 2,048 current weights; bias: float. Return (new_weight, new_bias)."""
    new_weight = weight.copy()

    # Only change kept (Pass 1): the classes separate at logit ~ +7, not 0.
    # Lower the bias by a round 7.0 so the P = 0.5 decision point sits there.
    # Weights are untouched, so ranking (AUROC) is identical to the unedited network.
    new_bias = bias - 7.0

    # Pass 2 (centring the weights to zero mean) was tested and reverted:
    # AUROC 0.9811 -> 0.9803, no improvement.

    return new_weight, new_bias
