# weights_diag_v3.py
import numpy as np


def make_weights():
    w1 = np.zeros((16, 1, 5, 5), dtype=np.float32)
    b1 = np.zeros(16, dtype=np.float32)
    w2 = np.zeros((32, 16, 3, 3), dtype=np.float32)
    b2 = np.zeros(32, dtype=np.float32)
    fc = np.zeros((32, 4, 4), dtype=np.float32)

    def unit(a):
        a = np.asarray(a, dtype=np.float32)
        return a / a.sum()

    y, x = np.mgrid[-2:3, -2:3]
    smooth = unit(np.outer([1, 2, 3, 2, 1], [1, 2, 3, 2, 1]))
    w1[0, 0] = smooth
    w1[1, 0] = -smooth
    b1[1] = 1
    for c, t in enumerate((.06, .18, .34, .52, .72), 2):
        w1[c, 0] = smooth
        b1[c] = -t

    across = 3 - np.abs(x)
    dy = unit((y > 0) * across) - unit((y < 0) * across)
    for c, k in enumerate((dy, -dy, dy.T, -dy.T), 7):
        w1[c, 0] = k

    for c, slope in enumerate((.5, -.5, 0.), 11):
        d = np.abs(y - slope * x)
        w1[c, 0] = unit(d <= .5) - unit(d >= 1.75)
    point = np.zeros((5, 5), dtype=np.float32)
    point[2, 2] = 1
    fine = point - unit(np.maximum(np.abs(y), np.abs(x)) == 2)
    w1[14, 0] = fine
    w1[15, 0] = -fine

    avg = unit(np.outer([1, 2, 1], [1, 2, 1]))
    ctr = np.zeros((3, 3), dtype=np.float32)
    ctr[1, 1] = 1
    surround = (np.ones((3, 3), dtype=np.float32) - ctr) / 8

    def mix(out, terms):
        for src, gain in terms:
            w2[out, src] += gain * avg

    mix(0, [(0, 1)])

    def ramp(out, lo_channel, hi_channel, width, sign):
        mix(out, [(lo_channel, sign / width),
                  (hi_channel, -sign / width)])

    ramp(1, 0, 2, .06, 1)
    ramp(1, 3, 4, .16, -1)
    ramp(2, 2, 3, .12, 1)
    ramp(2, 4, 5, .18, -1)
    ramp(3, 3, 4, .16, 1)
    ramp(3, 5, 6, .20, -1)
    ramp(4, 4, 5, .18, 1)
    mix(4, [(6, -1 / .28)])
    ramp(5, 5, 6, .20, 1)

    mix(6, [(1, -1)])
    b2[6] = 1
    mix(7, [(0, 1), (1, 1)])
    b2[7] = -1
    w2[8, 0] = ctr - surround
    w2[9, 0] = surround - ctr
    for c in range(10, 19):
        mix(c, [(c - 3, 1)])

    mix(19, [(0, 1), (7, -.85), (8, -.85), (9, -.55), (10, -.55)])
    b2[19] = -.22

    # R = I + pooled_complement - 1 in an interior neighborhood.
    # At the conv2 boundary use a center-only measurement for these
    # two channels everywhere: no padded complement values are needed.
    for c, extra_floor in ((20, 0.), (21, .04)):
        w2[c, 0] = (.18 - 1.) * ctr
        w2[c, 1] = -ctr
        b2[c] = 1. - .01 - extra_floor

    mix(22, [(7, 1), (8, 1), (9, -.8), (10, -.8)])
    mix(23, [(7, 1), (8, 1)])
    b2[23] = -.10

    wide = np.outer([-1., 0., 1.], [.25, .50, .25])
    for c, k in enumerate((wide, -wide, wide.T, -wide.T), 24):
        w2[c, 0] = k
    ridge = np.outer([-.5, 1., -.5], [.25, .50, .25])
    w2[28, 0] = ridge
    w2[29, 0] = -ridge
    w2[30, 0] = ridge.T
    w2[31] = w2[2]
    mix(31, [(7, -1.5), (8, -1.5), (9, -1.), (10, -1.)])

    lung = unit([[0, .2, .2, 0],
                 [.6, 2.2, 1.9, .6],
                 [.8, 2.3, 1.3, .8],
                 [0, .1, .1, 0]])
    ribs = unit([[.1, .3, .3, .1],
                 [1.3, 1.3, 1.3, 1.3],
                 [1.5, 1.2, .9, 1.5],
                 [.1, .1, .1, .1]])
    whole = np.full((4, 4), 1 / 16, dtype=np.float32)
    broad = .5 * whole + .5 * ribs

    bias = 0.

    def vote(c, grid, gain, neutral):
        nonlocal bias
        fc[c] += grid * gain
        bias -= gain * neutral

    vote(7, whole, -40., .05)
    for c in (10, 11, 12, 13):
        vote(c, broad, -8., .04)
    for c in (14, 15, 17, 18):
        vote(c, broad, -4., .03)
    vote(6, lung - whole, 2., .10)
    vote(19, lung - whole, 2., .05)
    vote(20, lung, 1 / .04, 0.)
    vote(21, lung, -1 / .04, 0.)

    return {
        "conv1.weight": w1,
        "conv1.bias": b1,
        "conv2.weight": w2,
        "conv2.bias": b2,
        "fc.weight": fc.reshape(1, 512),
        "fc.bias": np.array([bias], dtype=np.float32),
    }
