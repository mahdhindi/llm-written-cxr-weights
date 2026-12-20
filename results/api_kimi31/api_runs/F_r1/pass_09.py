# weights_diag_v9.py
import numpy as np
import math

def make_weights():
    """Thorax-masked intensity and texture classifier."""
    w1 = np.zeros((16, 1, 5, 5), dtype=np.float64)
    b1 = np.zeros(16, dtype=np.float64)
    w2 = np.zeros((32, 16, 3, 3), dtype=np.float64)
    b2 = np.zeros(32, dtype=np.float64)
    wf = np.zeros((1, 512), dtype=np.float64)
    bf = np.zeros(1, dtype=np.float64)

    q = np.array([1., 4., 6., 4., 1.])
    G = np.outer(q, q) / 256.
    dx = np.outer(q, np.array([-1., -2., 0., 2., 1.]))
    dx /= np.abs(dx).sum()
    dy = dx.T
    yy, xx = np.mgrid[0:5, 0:5]
    d1 = G * (xx - yy)
    d1 /= np.abs(d1).sum()
    d2 = G * (xx + yy - 4.)
    d2 /= np.abs(d2).sum()
    delta = np.zeros((5, 5))
    delta[2, 2] = 1.
    lap = .5 * (delta - G)

    w1[0, 0] = G
    w1[1, 0], b1[1] = -G, .45
    w1[2, 0], b1[2] = G, -.35
    w1[3, 0], b1[3] = G, -.60
    w1[4, 0], w1[5, 0] = dx, -dx
    w1[6, 0], w1[7, 0] = dy, -dy
    w1[8, 0], w1[9, 0] = d1, -d1
    w1[10, 0], w1[11, 0] = d2, -d2
    w1[12, 0], w1[13, 0] = lap, -lap
    w1[14, 0] = delta
    w1[15, 0], b1[15] = -G, .30

    avg = np.ones((3, 3)) / 9.
    smooth = np.outer(np.array([1., 2., 1.]),
                      np.array([1., 2., 1.])) / 16.

    def add(c, i, k, s=1.):
        w2[c, i] += s * k

    add(0, 0, avg)
    add(1, 0, smooth)
    add(2, 1, avg)
    add(3, 15, avg)
    add(4, 2, avg)
    add(5, 3, avg)
    for i in (4, 5):
        add(6, i, avg)
        add(10, i, avg)
    for i in (6, 7):
        add(7, i, avg)
        add(11, i, avg)
    for i in (8, 9, 10, 11):
        add(8, i, avg, .5)
    for i in (12, 13):
        add(9, i, avg)
    b2[10] = -.025
    b2[11] = -.025
    for i in (4, 5, 6, 7, 12, 13):
        add(12, i, avg, .5)
    for i in (4, 5, 6, 7):
        add(13, i, avg, -1.)
    b2[13] = .035

    kx = np.outer(np.array([.25, .5, .25]), np.array([-.5, 0., .5]))
    add(14, 0, kx)
    add(15, 0, -kx)
    add(16, 0, kx.T)
    add(17, 0, -kx.T)
    add(18, 14, avg)
    add(19, 14, avg)
    b2[19] = -.55
    add(20, 0, avg)
    b2[20] = -.25
    add(21, 0, avg, -1.)
    b2[21] = .55
    add(22, 0, avg, -1.)
    b2[22] = .25
    add(23, 0, avg)
    b2[23] = -.55
    for i in (12, 13):
        add(24, i, avg)
        add(25, i, avg, -1.)
    b2[24] = -.040
    b2[25] = .025

    for i in (4, 5, 6, 7):
        add(26, i, avg, -1.)
        add(28, i, avg, 1.)
        add(30, i, avg, -1.)
    add(26, 0, avg, .08)
    b2[26] = .005
    add(28, 0, avg, -.06)
    add(30, 0, avg, .06)
    b2[30] = .010
    for i in (12, 13):
        add(27, i, avg, -1.)
        add(29, i, avg, 1.)
        add(31, i, avg, -1.)
    add(27, 0, avg, .04)
    b2[27] = .002
    add(29, 0, avg, -.03)
    add(31, 0, avg, .03)
    b2[31] = .004

    mask = np.array([
        [.25, .75, .75, .25],
        [1., 1., 1., 1.],
        [1., 1., 1., 1.],
        [0., .75, .75, 0.],
    ])
    mask /= mask.sum()

    for ch, gain in ((0, -8.), (12, -200.), (13, 100.), (25, 300.)):
        for r in range(4):
            for c in range(4):
                wf[0, ch * 16 + r * 4 + c] = gain * mask[r, c]
    bf[0] = 8. * .45 + 200. * .05 - 100. * .010 - 300. * .015

    return {
        "conv1.weight": w1, "conv1.bias": b1,
        "conv2.weight": w2, "conv2.bias": b2,
        "fc.weight": wf, "fc.bias": bf,
    }
