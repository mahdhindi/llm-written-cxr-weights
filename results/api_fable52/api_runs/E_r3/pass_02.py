# edit_v2.py
import numpy as np
import math

def edit(weight, bias):
    """weight: numpy array of the 2,048 current weights; bias: float. Return (new_weight, new_bias)."""
    new_weight = weight.copy()

    # Hypothesis: the network over-calls pneumonia because the features that argue
    # for "normal" (those with negative weights) have too little say relative to the
    # features that argue for "pneumonia" (positive weights).
    # Give the normal-evidence side 25% more weight; leave the positive side untouched.
    neg_boost = 1.25
    negative = new_weight < 0
    new_weight[negative] = new_weight[negative] * neg_boost

    # Keep the pass-1 bias shift (cut-off moved into the class-overlap region) so that
    # this pass differs from pass 1 only by the weight edit.
    shift = 6.6
    new_bias = float(bias) - shift

    return new_weight, new_bias
