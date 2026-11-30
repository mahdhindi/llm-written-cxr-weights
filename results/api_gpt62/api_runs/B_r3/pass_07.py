# weights_zeroshot.py
# PRACTICE PASS 7
import numpy as np
import math


def make_weights():
    """Brightness, rib relief, silhouettes, and signed medial contrast."""
    w1 = np.zeros((16, 1, 5, 5), dtype=np.float32)
    b1 = np.zeros(16, dtype=np.float32)
    w2 = np.zeros((32, 16, 3, 3), dtype=np.float32)
    b2 = np.zeros(32, dtype=np.float32)
    wf = np.zeros((32, 4, 4), dtype=np.float32)

    g5 = np.array([1, 4, 6, 4, 1], dtype=np.float32) / 16.0
    w1[0, 0] = np.outer(g5, g5)
    w1[1, 0] = -w1[0, 0]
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
        w2[k, 0] = 0.5 * kernel
        w2[k, 1] = -0.5 * kernel
        w2[k, 2] = 0.5 * kernel

    def capped_response(start, kernel, floor, cap, spatial_vote):
        for j, threshold, sign in [(0, floor, 1.0),
                                   (1, floor + cap, -1.0)]:
            k = start + j
            midpoint_filter(k, kernel)
            b2[k] = -threshold
            wf[k] = sign * spatial_vote

    second = np.array([-0.5, 1.0, -0.5], dtype=np.float32)
    horizontal = np.outer(second, g3)
    relief_gain = 60.0
    for start, kernel, vote in [
        (7, horizontal, -relief_gain),
        (11, horizontal.T, 0.5 * relief_gain),
    ]:
        for offset, polarity in [(0, 1.0), (2, -1.0)]:
            capped_response(start + offset, polarity * kernel,
                            0.0, 0.10, vote * grid)

    step_down = np.outer(np.array([-1, 0, 1], dtype=np.float32), g3)
    basal_grid = np.array([
        [0,  0,  0,  0],
        [0,  0,  0,  0],
        [13, 30, 12, 15],
        [5,  12,  6,  7],
    ], dtype=np.float32)
    basal_grid /= basal_grid.sum()
    basal_gain = 80.0
    capped_response(15, step_down, 0.08, 0.12, -basal_gain * basal_grid)

    bright_right = np.zeros((4, 4), dtype=np.float32)
    bright_left = np.zeros_like(bright_right)
    bright_right[1, 1], bright_right[2, 1] = 0.10, 0.35
    bright_left[1, 2], bright_left[2, 2] = 0.10, 0.45

    medial_gain = 40.0
    step_right = step_down.T
    capped_response(17, step_right, 0.08, 0.12, -medial_gain * bright_right)
    capped_response(19, -step_right, 0.08, 0.12, -medial_gain * bright_left)

    # D is positive for brighter tissue on the right.
    # [max(1+D) - max(1-D)]/2 = [max(D) + min(D)]/2.
    # The opposite spatial votes cancel the constant offsets exactly.
    contrast_gain = 20.0
    inward_sign = bright_right - bright_left
    for k, sign in [(21, 1.0), (22, -1.0)]:
        midpoint_filter(k, sign * step_right)
        b2[k] = 1.0
        wf[k] = -0.5 * sign * contrast_gain * inward_sign

    brightness_constant = lower + upper * black_value
    bf = np.array([
        math.log(2.0)
        + brightness_gain * (brightness_constant - 0.52)
        + relief_gain * 0.03
        + (basal_gain + medial_gain) * 0.006
        + contrast_gain * 0.03
    ], dtype=np.float32)

    return {
        "conv1.weight": w1,
        "conv1.bias": b1,
        "conv2.weight": w2,
        "conv2.bias": b2,
        "fc.weight": wf.reshape(1, 512),
        "fc.bias": bf,
    }
