# edit_v1.py
import numpy as np
import math

def edit(weight, bias):
    """weight: numpy array of the 2,048 current weights; bias: float. Return (new_weight, new_bias)."""
    new_weight = weight.copy()          # weights untouched in this pass

    # PASS 0 showed pneumonia images sitting at logits of roughly +7 and above,
    # while normal images spread from about -9 to +9, so the P = 0.5 cut-off (logit 0)
    # is far below the region where the two classes separate.
    # Shift every logit down by 6.6 so that the cut-off lands in the overlap region.
    # This cannot change the ranking (AUROC); it only repositions the 0.5 decision point.
    shift = 6.6
    new_bias = float(bias) - shift

    return new_weight, new_bias
