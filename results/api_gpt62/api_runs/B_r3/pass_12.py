# weights_zeroshot.py
# PRACTICE PASS 12
import math
import numpy as np


def make_weights():
    """Pass 11 features with a within-film reference for structural relief."""
    w1 = np.zeros((16, 1, 5, 5), dtype=np.float32)
    b1 = np.zeros(16, dtype=np.float32)
    w2 = np.zeros((32, 16, 3, 3), dtype=np.float32)
    b2 = np.zeros(32, dtype=np.float32)
    wf = np.zeros((32, 4, 4), dtype=np.float32)

    g5 = np.array([1, 4, 6, 4, 1], dtype=np.float32) / 16.0
    smooth = np.outer(g5, g5)
    w1[0, 0] = smooth
    w1[1, 0] = -smooth
    b1[1:3] = 1.0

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

    # New reference: each orientation receives the same total gain.
    reference = np.zeros((4, 4), dtype=np.float32)
    reference[0, 1:3] = 0.35
    reference[3, 1:3] = 0.15
    reference_gain = 15.0

    second = np.array([-0.5, 1.0, -0.5], dtype=np.float32)
    horizontal = np.outer(second, g3)
    relief_gain = 60.0
    for start, kernel, vote in [
        (7, horizontal, -relief_gain),
        (11, horizontal.T, 0.5 * relief_gain),
    ]:
        spatial_vote = vote * grid + reference_gain * reference
        for offset, polarity in [(0, 1.0), (2, -1.0)]:
            capped_response(start + offset, polarity * kernel,
                            0.0, 0.10, spatial_vote)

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

    contrast_gain = 20.0
    inward_sign = bright_right - bright_left
    for k, sign in [(21, 1.0), (22, -1.0)]:
        midpoint_filter(k, sign * step_right)
        b2[k] = 1.0
        wf[k] = -0.5 * sign * contrast_gain * inward_sign

    w1[12, 0] = -smooth
    b1[12] = 0.45
    yy, xx = np.mgrid[-2:3, -2:3]
    line_gain = 60.0
    for i, dx in enumerate([0, 1, -1]):
        norm = math.sqrt(1.0 + dx * dx)
        along = (yy + dx * xx) / norm
        across = (xx - dx * yy) / norm

        def strip(center):
            a = np.exp(-0.5 * (along / 1.3) ** 2
                       -0.5 * ((across - center) / 0.50) ** 2)
            return a / a.sum()

        left, center, right = strip(-1.8), strip(0.0), strip(1.8)
        c = 3 + 3 * i
        w1[c, 0] = 0.5 * (left + right) - center
        b1[c] = 1.0
        w1[c + 1, 0] = left - right
        w1[c + 2, 0] = right - left

        track = np.zeros((3, 3), dtype=np.float32)
        for offset, weight in [(-1, 0.25), (0, 0.50), (1, 0.25)]:
            track[1 + offset, 1 + offset * dx] = weight

        for j, threshold, sign in [(0, 0.018, 1.0), (1, 0.078, -1.0)]:
            k = 23 + 2 * i + j
            w2[k, c] = track
            w2[k, 2] = -track
            w2[k, c + 1] = -0.5 * track
            w2[k, c + 2] = -0.5 * track
            w2[k, 12] = -0.30 * track
            b2[k] = -threshold
            wf[k] = sign * (line_gain / 3.0) * grid

    a = np.zeros((3, 3), dtype=np.float32)
    a[1, :] = second
    b = a.T.copy()
    peak_grid = np.array([
        [0,  0,  0,  0],
        [8,  22, 22,  8],
        [7,  18,  8,  7],
        [0,  0,  0,  0],
    ], dtype=np.float32)
    peak_grid /= peak_grid.sum()
    for k, kernel, sign in [(29, a + b, 1.0),
                            (30, a, -1.0),
                            (31, b, -1.0)]:
        midpoint_filter(k, kernel)
        b2[k] = -0.04
        wf[k] = sign * 40.0 * peak_grid

    brightness_constant = lower + upper * black_value
    bf = np.array([
        math.log(2.0)
        + brightness_gain * (brightness_constant - 0.52)
        + relief_gain * 0.03
        + (basal_gain + medial_gain) * 0.006
        + contrast_gain * 0.03
        - 2.0 * reference_gain * 0.02
    ], dtype=np.float32)

    return {
        "conv1.weight": w1,
        "conv1.bias": b1,
        "conv2.weight": w2,
        "conv2.bias": b2,
        "fc.weight": wf.reshape(1, 512),
        "fc.bias": bf,
    }
