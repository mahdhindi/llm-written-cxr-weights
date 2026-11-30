# weights_zeroshot.py
# PRACTICE PASS 3
import numpy as np


def make_weights():
    """Return the six parameter arrays for brightness, relief and edge direction."""
    w1 = np.zeros((16, 1, 5, 5), dtype=np.float32)
    b1 = np.zeros(16, dtype=np.float32)
    w2 = np.zeros((32, 16, 3, 3), dtype=np.float32)
    b2 = np.zeros(32, dtype=np.float32)
    wf = np.zeros((32, 4, 4), dtype=np.float32)

    g5 = np.array([1, 4, 6, 4, 1], dtype=np.float32) / 16.0
    smooth = np.outer(g5, g5)
    w1[0, 0] = smooth
    w1[1, 0] = -smooth
    b1[1] = 1.0
    b1[2] = 1.0

    # Positive and negative edge magnitudes survive ReLU separately.
    d5 = np.array([-0.5, -0.5, 0, 0.5, 0.5], dtype=np.float32)
    edge = np.outer(d5, g5)
    w1[3, 0] = edge
    w1[4, 0] = -edge
    w1[5, 0] = edge.T
    w1[6, 0] = -edge.T

    g3 = np.array([1, 2, 1], dtype=np.float32) / 4.0
    local = np.outer(g3, g3)
    lo, hi, black = 0.20, 0.64, 0.09
    black_value = 0.40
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
    brightness_gain = 3.0
    for k, coeff in enumerate(mix):
        wf[k] = brightness_gain * coeff * grid

    second = np.array([-0.5, 1.0, -0.5], dtype=np.float32)
    horizontal = np.outer(second, g3)
    relief_gain = 60.0
    for start, kernel, vote in [
        (7, horizontal, -relief_gain),
        (11, horizontal.T, 0.5 * relief_gain),
    ]:
        for offset, polarity in [(0, 1.0), (2, -1.0)]:
            for j, threshold, coeff in [(0, 0.0, 1.0), (1, 0.10, -1.0)]:
                k = start + offset + j
                weighted = 0.5 * polarity * kernel
                w2[k, 0] = weighted
                w2[k, 1] = -weighted
                w2[k, 2] = weighted
                b2[k] = -threshold
                wf[k] = vote * coeff * grid

    # If z is local edge dominance, paired hinges give
    # clip(maxpool(z) - floor, 0, cap) exactly.
    floor, cap = 0.008, 0.04
    for start, along, across, vote in [
        (15, (3, 4), (5, 6), -75.0),
        (17, (5, 6), (3, 4), +37.5),
    ]:
        for j, threshold, coeff in [
            (0, floor, 1.0), (1, floor + cap, -1.0)
        ]:
            k = start + j
            for c in along:
                w2[k, c] = local
            for c in across:
                w2[k, c] = -1.25 * local
            b2[k] = -threshold
            wf[k] = vote * coeff * grid

    constant = lower + upper * black_value
    bf = np.array([
        brightness_gain * (constant - 0.52) + relief_gain * 0.03
    ], dtype=np.float32)

    return {
        "conv1.weight": w1,
        "conv1.bias": b1,
        "conv2.weight": w2,
        "conv2.bias": b2,
        "fc.weight": wf.reshape(1, 512),
        "fc.bias": bf,
    }
