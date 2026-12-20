# edit_v2.py
import numpy as np
import math

def edit(weight, bias):
    """weight: numpy array of the 2,048 current weights; bias: float. Return (new_weight, new_bias)."""
    new_weight = weight.copy()

    # Hypothesis test: remove the common-mode component of the weights.
    # Features are all >= 0, so the mean weight (+0.0032) adds
    # mean_w * sum(features) to every logit -- a term that depends only on
    # total activation, not on which features fire. Centre the weights to zero mean.
    mean_w = float(new_weight.mean())
    new_weight = new_weight - mean_w

    # Pass 1 (kept): decision point moved from logit 0 to logit 7.
    new_bias = bias - 7.0

    # Provisional compensation for the logit drop caused by centring
    # (~ mean_w * typical feature sum, guessed at ~3). Does not affect AUROC;
    # will be re-centred from the practice results if this edit is kept.
    new_bias = new_bias + 3.0

    return new_weight, new_bias
