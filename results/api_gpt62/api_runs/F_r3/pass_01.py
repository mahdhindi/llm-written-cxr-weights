# weights_diag_v1.py
import numpy as np


def make_weights():
    k = np.zeros((16, 1, 5, 5), dtype=np.float32)
    b = np.zeros(16, dtype=np.float32)
    w = np.zeros((32, 16, 3, 3), dtype=np.float32)
    d = np.zeros(32, dtype=np.float32)
    fc = np.zeros((32, 4, 4), dtype=np.float32)

    def contrast(shape, window):
        # Weighted center-surround comparison with unit positive mass.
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

    # H = smoothed bright envelope; L = 1 - smoothed complement.
    for j, th in ((0, 0.20), (1, 0.56)):
        w[j, 1] = -avg
        d[j] = 1.0 - th
    for j, th in ((2, 0.45), (3, 0.75)):
        w[j, 0] = avg
        d[j] = -th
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

        # Filter the mid-envelope (H+L)/2; the constant in L
        # cancels in a zero-DC line kernel.
        broad = contrast(np.exp(-0.5 * (t / 0.48)**2),
                         np.ones_like(t, dtype=np.float64))
        for j, sign in ((10+2*i, 1), (11+2*i, -1)):
            w[j, 0] = 0.5 * sign * broad
            w[j, 1] = -0.5 * sign * broad

    # Quiet, relatively dense tissue: L minus texture penalties.
    for j, th in ((18, 0.30), (19, 0.56)):
        w[j, 1] = -avg
        d[j] = 1.0 - th
        for ch in range(2, 8):
            w[j, ch] = -0.24 * avg
        for ch in range(10, 14):
            w[j, ch] = -0.15 * avg

    # Quiet, dark space: threshold - H - 0.4*(H-L).
    for j, th in ((20, 0.45), (21, 0.16)):
        w[j, 0] = -1.4 * avg
        w[j, 1] = -0.4 * avg
        d[j] = th + 0.4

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
    ribs = mask([1.2, 1.6, 1.6, 1.2], [1, 1.5, 1.1, 1])
    rim = mask([2, 1, 1, 2], [2, 1, 1, 2])

    terms = [
        (0, 5, lung), (1, -5, lung),
        (2, -2, lung), (3, 2, lung),
        (4, -10, ribs), (5, 10, ribs),
        (6, -2.4, ribs), (7, -2.4, ribs), (8, -2.4, ribs),
        (10, -1.2, ribs), (11, -1.2, ribs),
        (12, -1.5, ribs), (13, -1.5, ribs),
        (14, -1.5, ribs), (15, -1.5, ribs),
        (18, 6, lung), (19, -6, lung),
        (20, -3, lung), (21, 3, lung),
        (22, 2, lung), (23, 2, lung),
        (24, -2, ribs), (25, -1, ribs),
        (26, -2, ribs), (27, -2, ribs),
        (28, -2, rim), (29, 2, rim),
    ]
    for j, scale, m in terms:
        fc[j] = scale * m

    return {
        "conv1.weight": k,
        "conv1.bias": b,
        "conv2.weight": w,
        "conv2.bias": d,
        "fc.weight": fc.reshape(1, 512),
        "fc.bias": np.array([0.9], dtype=np.float32),
    }
