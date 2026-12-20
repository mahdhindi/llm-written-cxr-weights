# edit_v2.py
import numpy as np
import math

def edit(weight, bias):
    """weight: numpy array of the 2,048 current weights; bias: float. Return (new_weight, new_bias)."""
    new_weight = weight.copy()

    # Designed edit: centre the weights.
    # Features are all >= 0 and the weights average +0.003212, so the logit
    # contains a term (mean weight) * (sum of all features) that rewards overall
    # activation strength regardless of content. Subtracting the mean weight
    # from every weight removes exactly that term.
    mean_w = float(np.mean(new_weight))
    new_weight = new_weight - mean_w

    # Placeholder bias: centring lowers all logits by an unknown amount
    # (mean_w * feature sum), so the pass-1 shift of -7 would be too low.
    # -3 is a middle guess to keep the overlap region readable; this pass is
    # judged on AUROC only, and the bias will be set afterwards if the edit is kept.
    new_bias = bias - 3.0

    return new_weight, new_bias
