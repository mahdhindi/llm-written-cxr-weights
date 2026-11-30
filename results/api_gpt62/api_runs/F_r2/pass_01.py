# weights_diag_v1.py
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
    # Hinges of a single density variable. Each ramp is a
    # difference of two hinges divided by their threshold interval.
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
    w2[20] = .22 * w2[2]
    mix(20, [(7, 1), (8, 1)])
    b2[20] = -.22
    mix(21, [(9, 1), (10, 1), (7, -.8), (8, -.8)])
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
    field = unit([[.2, .5, .5, .2],
                  [.7, 1, 1, .7],
                  [.7, 1, 1, .7],
                  [.2, .5, .5, .2]])

    bias = 0.
    def vote(c, grid, gain, neutral):
        nonlocal bias
        fc[c] += grid * gain
        bias -= gain * neutral

    vote(0, lung, 2.0, .46)
    vote(1, lung, -.8, .11)
    vote(2, lung, -1.4, .32)
    vote(3, lung, .9, .55)
    vote(5, field, -1.2, .24)
    vote(6, lung, 1.6, .41)
    for c in (10, 11):
        vote(c, ribs, -4.5, .05)
    for c in (14, 15):
        vote(c, ribs, -3., .032)
    vote(16, ribs, -2., .030)
    vote(19, lung, 3.2, .16)
    vote(20, ribs, -2.5, .035)
    vote(23, ribs, -2.5, .042)
    vote(28, ribs, -2., .045)
    vote(29, ribs, -2., .042)
    vote(31, lung, -.6, .24)

    return {
        "conv1.weight": w1,
        "conv1.bias": b1,
        "conv2.weight": w2,
        "conv2.bias": b2,
        "fc.weight": fc.reshape(1, 512),
        "fc.bias": np.array([bias], dtype=np.float32),
    }
