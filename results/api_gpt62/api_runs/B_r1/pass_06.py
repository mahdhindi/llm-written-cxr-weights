# weights_zeroshot.py
# PRACTICE PASS 6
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

    def tissue(out, values):
        slopes = np.diff(np.array(values, dtype=float)) / np.diff(knots)
        coeff = np.diff(np.r_[0., slopes, 0.])
        w2[out, :8] = coeff[:, None, None] / 9.

    tissue(0, [0., 0., 1., 1., .50, 0., 0., 0.])
    tissue(1, [0., 0., 0., .10, .90, 1., .30, 0.])
    tissue(2, [0., 0., 0., 0., 0., .12, .95, 0.])

    for out, ridge, cross, path in [
        (3, 9, 11, [(1, 0), (1, 1), (1, 2)]),
        (4, 10, 12, [(0, 0), (1, 1), (2, 2)]),
        (31, 12, 10, [(2, 0), (1, 1), (0, 2)]),
    ]:
        for r, c in path:
            w2[out, ridge, r, c] = 1. / 3.
            w2[out, cross, r, c] = -.6 / 3.
            w2[out, 15, r, c] = -.3 / 3.
        b2[out] = -.004

    # For an interior stencil let m=1-h[8] and M=h[0].
    # Base response: mean(m - 2*(M-m)) - 1.5*mean(fine ridges).
    # Subtracting the second pooled channel from the first caps the
    # positive response at .24, since their preactivations differ
    # only in the threshold and max pooling is monotone.
    for out, threshold in [(5, .40), (6, .64)]:
        w2[out, 8] = -3. / 9.
        w2[out, 0] = -2. / 9.
        w2[out, 9:15] = -1.5 / (6. * 9.)
        b2[out] = 3. - threshold

    w2[7, 0, 1, 1] = 1.
    for r in (0, 2):
        for c in (0, 2):
            w2[7, 0, r, c] = -.25
    w2[7, 9:13, 1, 1] = -.15
    w2[7, 15, 1, 1] = -.35
    b2[7] = -.012
    w2[8, 9:15] = 1. / (6. * 9.)

    support = np.array([0., 0., .55, 1., 1., 1., 1., 1.])
    for out, pivot in [(9, .50), (11, .65)]:
        tissue(out, support * np.maximum(knots - pivot, 0.))
        tissue(out + 1, support * np.maximum(pivot - knots, 0.))

    def border_pair(first, hi, lo):
        for out, threshold in [(first, .025), (first + 1, .225)]:
            for r, c in hi:
                w2[out, 0, r, c] = 1. / 3.
            for r, c in lo:
                w2[out, 0, r, c] = 9. / 3.
                w2[out, 2, r, c] = -10. / 3.
            b2[out] = -10. * .065 - threshold

    border_pair(13, [(2, c) for c in range(3)],
                    [(0, c) for c in range(3)])
    border_pair(15, [(r, 2) for r in range(3)],
                    [(r, 0) for r in range(3)])
    border_pair(17, [(r, 0) for r in range(3)],
                    [(r, 2) for r in range(3)])

    horizontal = np.outer([-.5, 1., -.5], [.25, .50, .25])
    diagonal = np.array([
        [ .25, -.10, -.30],
        [-.10,  .50, -.10],
        [-.30, -.10,  .25],
    ])
    orientations = [horizontal, diagonal, np.fliplr(diagonal)]
    for i, k in enumerate(orientations):
        for j, sign in enumerate((1., -1.)):
            first = 19 + 4 * i + 2 * j
            for out, threshold in [(first, .008), (first + 1, .108)]:
                w2[out, 0] = sign * k
                w2[out, 0] += 2. / 9.
                w2[out, 2] = -2. / 9.
                b2[out] = -2. * .065 - threshold

    def unit_grid(rows):
        grid = np.array(rows, dtype=float)
        return grid / grid.sum()

    lung = unit_grid([
        [.05, .35, .35, .05],
        [.60, 1.15, 1.10, .60],
        [.85, 1.20, .85, .85],
        [.10, .30, .15, .10],
    ])
    ref = unit_grid([
        [.05, .75, .75, .05],
        [.10, .04, .04, .10],
        [.06, .06, .75, .06],
        [.10, 1.20, 1.05, .10],
    ])
    for ch, gain in [(0, -1.6), (1, .8), (2, .4),
                     (7, 4.), (8, -2.5), (9, 12.), (10, -12.)]:
        wf[ch] = .5 * gain * lung
    wf[11] = -6. * ref
    wf[12] = 6. * ref
    wf[5] = 8. * lung - 2. * ref
    wf[6] = -wf[5]

    diaphragm = unit_grid([
        [0., 0., 0., 0.],
        [.03, .08, .04, .03],
        [.80, 1.30, .85, .80],
        [.50, .55, .40, .50],
    ])
    lateral = np.array([
        [-.03, +.06, -.06, +.03],
        [-.70, +.55, -.55, +.70],
        [-.80, +.60, -1.10, +.80],
        [-.08, +.06, -.06, +.08],
    ])
    lateral /= np.abs(lateral).sum()
    for first, grid, gain in [
        (13, diaphragm, 11.),
        (15, np.maximum(lateral, 0.), 9.),
        (17, np.maximum(-lateral, 0.), 9.),
    ]:
        wf[first] = -gain * grid
        wf[first + 1] = gain * grid

    ribs = unit_grid([
        [.02, .16, .16, .02],
        [.66, 1.25, 1.20, .66],
        [.75, 1.00, .40, .75],
        [.04, .06, .04, .04],
    ])
    for i, share in enumerate((.50, .25, .25)):
        for first in (19 + 4 * i, 21 + 4 * i):
            wf[first] = -30. * share * ribs
            wf[first + 1] = 30. * share * ribs

    line_gain = 45.
    for ch, share in [(3, .50), (4, .25), (31, .25)]:
        wf[ch] = -line_gain * share * ribs

    bias = .90 + line_gain * .01 + .5 * math.log(3.) - (8.*.06 - 2.*.12)
    return {
        "conv1.weight": w1,
        "conv1.bias": b1,
        "conv2.weight": w2,
        "conv2.bias": b2,
        "fc.weight": wf.reshape(1, 512),
        "fc.bias": np.array([bias], dtype=np.float32),
    }
