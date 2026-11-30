# weights_diag_v1.py
import numpy as np

def make_weights():
    a = np.zeros((16, 1, 5, 5), dtype=np.float32)
    b = np.zeros(16, dtype=np.float32)
    c = np.zeros((32, 16, 3, 3), dtype=np.float32)
    d = np.zeros(32, dtype=np.float32)
    f = np.zeros((32, 4, 4), dtype=np.float32)

    v = np.array([1, 2, 3, 2, 1], dtype=np.float32) / 9
    blur = np.outer(v, v)
    a[0, 0] = blur
    a[1:6, 0] = -blur
    b[1:6] = [1, .08, .18, .38, .55]

    y, x = np.mgrid[-2:3, -2:3]
    for i, coord in enumerate((y, x, y+x, y-x)):
        # Compare two smoothed half patches across the center line.
        side = blur * (coord > 0)
        k = (side - side[::-1, ::-1]) / side.sum()
        a[6+2*i, 0] = k
        a[7+2*i, 0] = -k

    small = np.zeros((5, 5), dtype=np.float32)
    u = np.array([1, 2, 1], dtype=np.float32) / 4
    small[1:4, 1:4] = np.outer(u, u)
    a[14, 0] = 2 * (small - blur)
    a[15, 0] = -a[14, 0]

    def tap(out, inp, gain):
        c[out, inp, 1, 1] += gain

    def low(out, lo_ch, hi_ch, width, gain):
        # A soft low-pass in intensity, using two darkness hinges.
        tap(out, hi_ch, gain / width)
        tap(out, lo_ch, -gain / width)

    tap(0, 0, 1)
    tap(1, 0, 1)
    tap(1, 1, 1)
    d[1] = -1

    low(2, 4, 5, .17, 1)
    low(2, 2, 3, .10, -1)
    d[3] = 1
    low(3, 4, 5, .17, -1)

    tap(4, 0, 1)
    d[4] = -.64
    # Triangular membership: zero at .18, one at .38, zero at .55.
    tap(5, 5, 1/.17)
    tap(5, 4, -(1/.17 + 1/.20))
    tap(5, 3, 1/.20)

    d[6] = 1
    low(6, 2, 3, .10, -1)
    tap(7, 0, 1)
    d[7] = -.60

    for i in range(4):
        tap(8+i, 6+2*i, 1)
        tap(8+i, 7+2*i, 1)
    for i in (6, 7, 8, 9):
        sign = 1 if i in (6, 7) else -1
        tap(12, i, sign)
        tap(13, i, -sign)
    tap(14, 14, 1)
    tap(15, 15, 1)

    # Balance each bar detector's positive and negative lobes.
    yy, xx = np.mgrid[-1:2, -1:2]
    for i, coord in enumerate((yy, xx, yy+xx, yy-xx)):
        mid = (coord == 0).astype(np.float32)
        sides = (coord != 0).astype(np.float32)
        k = mid/mid.sum() - sides/sides.sum()
        c[16+2*i, 0] = k
        c[17+2*i, 0] = -k

    spot = np.full((3, 3), -1/8, dtype=np.float32)
    spot[1, 1] = 1
    for j, sign in ((24, 1), (25, -1), (26, 1), (27, -1)):
        c[j, 0] = sign * spot
        if j >= 26:
            tap(j, 6, -.5)
            tap(j, 7, -.5)

    # Use the lower local intensity to demand that bright areas
    # extend into interspaces, not just across the crest of a rib.
    tap(28, 1, -1)
    d[28] = 1 - .33
    tap(29, 1, 1)
    d[29] = .38 - 1
    tap(29, 3, -2.5)
    for j in (28, 29):
        for i in (6, 7, 8, 9):
            tap(j, i, -.85)

    c[30, 0] = np.ones((3, 3), dtype=np.float32)/9
    for i in (6, 7, 8, 9):
        tap(31, i, 1)

    def region(rows):
        r = np.array(rows, dtype=np.float32)
        return r / r.sum()

    lung = region([[0, 0, 0, 0],
                   [.6, 1.2, 1.05, .6],
                   [.7, 1.25, .85, .7],
                   [0, 0, 0, 0]])
    upper = region([[0, 1, 1, 0],
                    [0, 0, 0, 0],
                    [0, 0, 0, 0],
                    [0, 0, 0, 0]])
    lower = upper[::-1].copy()
    lateral = region([[0, 0, 0, 0],
                      [1, 0, 0, 1],
                      [1, 0, 0, 1],
                      [0, 0, 0, 0]])

    f[0] = 4 * (lung - .50*upper - .25*lower)
    f[1] = -5 * lung
    f[2] = -1.8 * lung
    f[3] = 1.1 * lung
    f[4] = -3 * lung
    f[5] = lung
    f[6] = .75 * (lateral - upper)
    f[7] = -4 * upper
    for j, gain in enumerate((-5, 1, -2, -2, -3, 1, 1, -1), 8):
        f[j] = gain * lung
    for j, gain in enumerate((-2, -2, .5, .5, -1, -1, -1, -1), 16):
        f[j] = gain * lung
    for j, gain in enumerate((.5, -.5, 3, -2, 5, -2.5), 24):
        f[j] = gain * lung
    f[30] = 1.5 * (lateral - upper)
    f[31] = -1.5 * upper

    return {"conv1.weight": a, "conv1.bias": b,
            "conv2.weight": c, "conv2.bias": d,
            "fc.weight": f.reshape(1, 512),
            "fc.bias": np.array([0], dtype=np.float32)}
