# weights_diag_v5.py
import numpy as np


def make_weights():
    k = np.zeros((16, 1, 5, 5), dtype=np.float32)
    b = np.zeros(16, dtype=np.float32)
    w = np.zeros((32, 16, 3, 3), dtype=np.float32)
    d = np.zeros(32, dtype=np.float32)
    fc = np.zeros((32, 4, 4), dtype=np.float32)

    def contrast(shape, window):
        a = window * (shape - (shape * window).sum() / window.sum())
        return a / np.maximum(a, 0).sum()

    def transverse(y, x, orient):
        if orient == 0:
            return y
        if orient == 1:
            return (y - 0.5 * x) / np.sqrt(1.25)
        if orient == 2:
            return (y + 0.5 * x) / np.sqrt(1.25)
        return x

    y, x = np.mgrid[-2:3, -2:3]
    r2 = y*y + x*x
    smooth = np.exp(-r2 / (2 * 1.15**2))
    smooth /= smooth.sum()
    k[0, 0] = smooth
    k[1, 0] = -smooth
    b[1] = 1.0

    taper = np.exp(-r2 / (2 * 2.1**2))
    for i in range(4):
        t = transverse(y, x, i)
        ridge = contrast(np.exp(-0.5 * (t / 0.72)**2), taper)
        k[2 + 2*i, 0] = ridge
        k[3 + 2*i, 0] = -ridge

    edgewin = np.exp(-r2 / (2 * 1.32**2))
    for first, coord in ((10, y), (12, x)):
        step = contrast(coord, edgewin)
        k[first, 0] = step
        k[first + 1, 0] = -step

    spot = contrast(np.exp(-r2 / (2 * 0.73**2)), taper)
    k[14, 0] = spot
    k[15, 0] = -spot

    v, u = np.mgrid[-1:2, -1:2]
    avg = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]],
                   dtype=np.float32) / 16.0

    # Coarse directed difference: right strip minus left strip.
    dx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                  dtype=np.float32) / 4.0
    cap = 0.10
    for low, strip, pos, neg in (
        (0, dx, 12, 13),
        (2, -dx, 13, 12),
        (20, dx.T, 10, 11),
    ):
        for j, extra in ((low, 0.0), (low + 1, cap)):
            # The mid-envelope is (conv1.0 + 1 - conv1.1)/2;
            # the constant cancels in the strip difference in the interior.
            w[j, 0] = 0.375 * strip
            w[j, 1] = -0.375 * strip
            w[j, pos] = 0.25 * avg
            w[j, neg] = -0.25 * avg
            d[j] = -0.025 - extra

    for j, th in ((4, 0.0), (5, 0.13)):
        w[j, 0] = avg
        w[j, 1] = avg
        d[j] = -1.0 - th

    for i in range(4):
        t = transverse(v, u, i)
        along = np.exp(-0.5 * (t / 0.48)**2)
        along /= along.sum()
        first = 2 + 2*i
        w[6+i, first] = along
        w[6+i, first+1] = along

        broad = contrast(np.exp(-0.5 * (t / 0.48)**2),
                         np.ones_like(t, dtype=np.float64))
        for j, sign in ((10+2*i, 1), (11+2*i, -1)):
            w[j, 0] = 0.5 * sign * broad
            w[j, 1] = -0.5 * sign * broad

    for j, th in ((18, 0.30), (19, 0.56)):
        w[j, 1] = -avg
        d[j] = 1.0 - th
        for ch in range(2, 8):
            w[j, ch] = -0.24 * avg
        for ch in range(10, 14):
            w[j, ch] = -0.15 * avg

    for j, ch in ((22, 14), (23, 15)):
        w[j, ch] = avg
        for i in range(4):
            w[j, 2 + 2*i + (ch-14)] = -0.18 * avg

    for j, first in ((24, 10), (25, 12)):
        w[j, first] = avg
        w[j, first+1] = avg
    for j, own, other in ((26, 7, 8), (27, 8, 7)):
        w[j] = w[own] - 0.75 * w[other]

    for j in (28, 29):
        w[j, 0] = avg
        d[j] = -0.56
    for ch in range(10, 14):
        w[28, ch] = 0.8 * avg

    w[30, 1] = -avg
    d[30] = 1.0
    w[31, 0] = avg

    def mask(row1, row2):
        m = np.array([[0, 0, 0, 0], row1, row2, [0, 0, 0, 0]],
                     dtype=np.float32)
        return m / m.sum()

    lung = mask([1, 3, 3, 1], [1, 3, 2, 1])
    rim = mask([2, 1, 1, 2], [2, 1, 1, 2])
    chest = np.ones((4, 4), dtype=np.float32)
    chest[1:3] = 1.5
    chest /= chest.sum()

    terms = [
        (4, -16, chest), (5, 16, chest),
        (6, -4, chest), (7, -4, chest), (8, -4, chest),
        (10, -2, chest), (11, -2, chest),
        (12, -2, chest), (13, -2, chest),
        (14, -2, chest), (15, -2, chest),
        (18, 2, lung), (19, -2, lung),
        (24, -5, chest), (25, -5, chest),
        (26, -2, chest), (27, -2, chest),
        (28, -2, rim), (29, 2, rim),
    ]
    for j, scale, m in terms:
        fc[j] = scale * m

    for low, m in (
        (0, mask([0, 1, 0, 0], [0, 1, 0, 0])),
        (2, mask([0, 0, 1, 0], [0, 0, 1, 0])),
        (20, mask([0, 0, 0, 0], [1, 2, 2, 1])),
    ):
        fc[low] = (-0.5 / cap) * m
        fc[low + 1] = -fc[low]

    return {
        "conv1.weight": k,
        "conv1.bias": b,
        "conv2.weight": w,
        "conv2.bias": d,
        "fc.weight": fc.reshape(1, 512),
        "fc.bias": np.array([2.875], dtype=np.float32),
    }
