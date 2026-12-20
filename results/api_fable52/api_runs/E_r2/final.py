# edit_final.py
import numpy as np
import math

def edit(weight, bias):
    """weight: numpy array of the 2,048 current weights; bias: float. Return (new_weight, new_bias)."""
    # Weights are left exactly as trained: three designed weight edits
    # (centring, emphasising large weights, equal votes) were each tested once
    # and none improved AUROC beyond noise, so none is kept.
    new_weight = weight.copy()

    # Bias-only correction (pass 1).
    # The unedited network put every pneumonia image and 58% of normal images
    # above P = 0.5. In logit terms, pneumonia images sat mostly at >= +7 and a
    # large group of normal images at +4..+8. Lowering the bias by 7.0 moves the
    # 0.5 decision point between the two groups. Ranking (AUROC) is unchanged.
    new_bias = bias - 7.0

    return new_weight, new_bias
