# edit_v3.py
import numpy as np
import math

def edit(weight, bias):
    """weight: numpy array of the 2,048 current weights; bias: float. Return (new_weight, new_bias)."""
    new_weight = weight.copy()

    # A fresh 2,048-input linear layer is normally initialised uniformly in
    # [-1/sqrt(2048), +1/sqrt(2048)] = [-0.0221, +0.0221].  The trained weights still
    # look like that uniform spread, but reach +/-0.030.  A weight outside the
    # initial range cannot have started there, so training must have pushed it
    # outward: its direction is confirmed by training rather than by the random start.
    init_bound = 1.0 / math.sqrt(new_weight.size)

    # Give those training-confirmed weights 50% more say; leave all others untouched.
    confirmed = np.abs(new_weight) > init_bound
    new_weight[confirmed] = new_weight[confirmed] * 1.5

    # Keep the pass-1 bias shift so this pass differs from pass 1 only by the weight edit.
    # (The pass-2 negative-weight boost is dropped: it did not improve AUROC.)
    shift = 6.6
    new_bias = float(bias) - shift

    return new_weight, new_bias
