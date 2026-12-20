# edit_v3.py
import numpy as np
import math

def edit(weight, bias):
    """weight: numpy array of the 2,048 current weights; bias: float. Return (new_weight, new_bias)."""
    w = weight.copy()

    # Designed edit: emphasise large-magnitude weights, de-emphasise small ones.
    # Rationale: a fresh 2048-input layer starts within about +/-1/sqrt(2048) = +/-0.022;
    # weights now reaching +/-0.030 were pushed outward by training, so their signs
    # are learned, while near-zero weights may carry little more than their start value.
    # Transform: sign(w) * w^2 / c.
    # c is computed from the weights only, chosen so that sum(new_w * w) = sum(w * w),
    # i.e. the projection onto the original weight vector (the logit scale) is preserved.
    c = float(np.sum(np.abs(w) ** 3) / np.sum(w ** 2))
    new_weight = np.sign(w) * (w ** 2) / c

    # Keep the pass-1 bias correction as the starting point (judged on AUROC only).
    new_bias = bias - 7.0

    return new_weight, new_bias
