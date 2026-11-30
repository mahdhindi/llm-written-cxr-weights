# weights_zeroshot.py
# PRACTICE PASS 4
import numpy as np


def make_weights():
    """Return weights for brightness, rib relief and basal boundary visibility."""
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

    def midpoint_filter(k, kernel):
        # Local midpoint of the pooled bright and dark envelopes.
        w2[k, 0] = 0.5 * kernel
        w2[k, 1] = -0.5 * kernel
        w2[k, 2] = 0.5 * kernel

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
                midpoint_filter(k, polarity * kernel)
                b2[k] = -threshold
                wf[k] = vote * coeff * grid

    # Top and bottom strips of a 3x3 neighborhood of envelope samples.
    # Cross-correlation with this sign responds to brighter tissue below.
    step_down = np.outer(np.array([-1, 0, 1], dtype=np.float32), g3)
    basal_grid = np.array([
        [0,  0,  0,  0],
        [0,  0,  0,  0],
        [13, 30, 12, 15],
        [5,  12,  6,  7],
    ], dtype=np.float32)
    basal_grid /= basal_grid.sum()

    basal_gain = 80.0
    for k, threshold, coeff in [(15, 0.08, 1.0), (16, 0.20, -1.0)]:
        midpoint_filter(k, step_down)
        b2[k] = -threshold
        wf[k] = -basal_gain * coeff * basal_grid

    brightness_constant = lower + upper * black_value
    bf = np.array([
        brightness_gain * (brightness_constant - 0.52)
        + relief_gain * 0.03
        + basal_gain * 0.006
    ], dtype=np.float32)

    return {
        "conv1.weight": w1,
        "conv1.bias": b1,
        "conv2.weight": w2,
        "conv2.bias": b2,
        "fc.weight": wf.reshape(1, 512),
        "fc.bias": bf,
    }
