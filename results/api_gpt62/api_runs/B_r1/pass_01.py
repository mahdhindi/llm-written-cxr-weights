# weights_zeroshot.py
# PRACTICE PASS 1
import numpy as np
import math


def make_weights():
    """Return the six fixed parameter arrays for WrittenCNN."""
    w1 = np.zeros((16, 1, 5, 5), dtype=np.float32)
    b1 = np.zeros(16, dtype=np.float32)
    w2 = np.zeros((32, 16, 3, 3), dtype=np.float32)
    b2 = np.zeros(32, dtype=np.float32)
    wf = np.zeros((32, 4, 4), dtype=np.float32)

    v = np.array([1., 4., 6., 4., 1.]) / 16.
    blur = np.outer(v, v)
    knots = np.array([0., .015, .065, .30, .41, .54, .68, .84])
    for i, t in enumerate(knots):
        w1[i, 0] = blur
        b1[i] = -t
    w1[8, 0] = -blur
    b1[8] = 1.

    # Across each ridge use a narrow central lobe and two flanks.
    # Normalize the lobes separately for zero response to a constant.
    y, x = np.mgrid[-2:3, -2:3]
    for i in range(4):
        theta = math.pi * i / 4.
        along = x * math.cos(theta) + y * math.sin(theta)
        across = y * math.cos(theta) - x * math.sin(theta)
        window = np.exp(-0.5 * (along / 1.45)**2)
        center = window * np.exp(-0.5 * (across / .55)**2)
        flanks = window * (
            np.exp(-0.5 * ((across - 1.8) / .60)**2)
            + np.exp(-0.5 * ((across + 1.8) / .60)**2)
        )
        w1[9 + i, 0] = center / center.sum() - flanks / flanks.sum()
    w1[13, 0] = -w1[9, 0]
    w1[14, 0] = -w1[11, 0]
    w1[15, 0] = -blur
    w1[15, 0, 2, 2] += 1.

    # A sum of threshold ramps draws a piecewise-linear tissue response.
    # Set the last slope to zero, i.e. hold the last value above .84.
    def tissue(out, values):
        slopes = np.diff(np.array(values, dtype=float)) / np.diff(knots)
        coeff = np.diff(np.r_[0., slopes, 0.])
        w2[out, :8] = coeff[:, None, None] / 9.

    tissue(0, [0., 0., 1., 1., .50, 0., 0., 0.])
    tissue(1, [0., 0., 0., .10, .90, 1., .30, 0.])
    tissue(2, [0., 0., 0., 0., 0., .12, .95, 0.])
    tissue(3, [0., 0., 0., 0., 0., 0., .14, .30])
    tissue(4, [0., 0., 0., .20, .13, 0., 0., 0.])

    for out, threshold in [(5, .48), (6, .72)]:
        w2[out, 8] = -1. / 9.
        b2[out] = 1. - threshold

    w2[7, 0, 1, 1] = 1.
    for r in (0, 2):
        for c in (0, 2):
            w2[7, 0, r, c] = -.25
    w2[7, 9:13, 1, 1] = -.15
    w2[7, 15, 1, 1] = -.35
    b2[7] = -.012
    w2[8, 9:15] = 1. / (6. * 9.)

    lung = np.array([
        [.05, .35, .35, .05],
        [.60, 1.15, 1.10, .60],
        [.85, 1.20, .85, .85],
        [.10, .30, .15, .10],
    ])
    lung /= lung.sum()
    ref = np.array([
        [.06, .70, .70, .06],
        [.06, .09, .09, .06],
        [.04, .09, .18, .04],
        [.10, 1.00, .85, .10],
    ])
    ref /= ref.sum()

    for ch, gain in [(0, -8.), (1, 4.), (2, 2.), (5, 3.),
                     (6, -3.), (7, 8.), (8, -5.)]:
        wf[ch] = gain * lung
    wf[3] = -3. * ref
    wf[4] = 3. * ref

    return {
        "conv1.weight": w1,
        "conv1.bias": b1,
        "conv2.weight": w2,
        "conv2.bias": b2,
        "fc.weight": wf.reshape(1, 512),
        "fc.bias": np.array([1.85], dtype=np.float32),
    }
