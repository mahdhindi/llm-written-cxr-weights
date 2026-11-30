# weights_zeroshot.py
# PRACTICE PASS 1
import numpy as np
import math


def make_weights():
    """Return the six parameter arrays of the aeration-only network."""
    w1 = np.zeros((16, 1, 5, 5), dtype=np.float32)
    b1 = np.zeros(16, dtype=np.float32)
    w2 = np.zeros((32, 16, 3, 3), dtype=np.float32)
    b2 = np.zeros(32, dtype=np.float32)
    wf = np.zeros((1, 512), dtype=np.float32)

    v = np.array([1, 4, 6, 4, 1], dtype=np.float32) / 16.0
    smooth = np.outer(v, v)
    w1[0, 0] = smooth
    w1[1, 0] = -smooth
    b1[1] = 1.0
    b1[2] = 1.0

    v = np.array([1, 2, 1], dtype=np.float32) / 4.0
    local = np.outer(v, v)

    lo, hi, black = 0.20, 0.64, 0.09
    black_value = 0.40
    # h[0] is the local bright envelope, h[2]-h[1] the dark one.
    # Each preactivation is sign * (u - threshold).
    hinges = [
        (-1.0, hi), (-1.0, lo), (-1.0, black),
        (+1.0, lo), (+1.0, hi), (+1.0, 0.0), (+1.0, black),
    ]
    for k, (sign, threshold) in enumerate(hinges):
        w2[k, 0] = sign * 0.30 * local
        w2[k, 1] = -sign * 0.70 * local
        w2[k, 2] = sign * 0.70 * local
        b2[k] = -sign * threshold

    grid = np.array([
        [0,  0,  0,  0],
        [11, 17, 17, 11],
        [9,  15, 10, 10],
        [0,  0,  0,  0],
    ], dtype=np.float32)
    grid /= grid.sum()

    lower, upper = 0.68, 0.32
    ramp = 1.0 / (hi - lo)
    toe = black_value / black
    mix = [
        -lower * ramp, lower * ramp, lower * toe,
        upper * ramp, -upper * ramp, -upper * toe, upper * toe,
    ]

    gain = 11.0
    for k, coeff in enumerate(mix):
        wf[0, 16*k:16*(k+1)] = gain * coeff * grid.ravel()

    # Constants of the falling-hinge and rising-hinge representations,
    # respectively. The spatial weights sum to one.
    constant = lower + upper * black_value
    bf = np.array([
        math.log(2.0) + gain * (constant - 0.52)
    ], dtype=np.float32)

    return {
        "conv1.weight": w1,
        "conv1.bias": b1,
        "conv2.weight": w2,
        "conv2.bias": b2,
        "fc.weight": wf,
        "fc.bias": bf,
    }
