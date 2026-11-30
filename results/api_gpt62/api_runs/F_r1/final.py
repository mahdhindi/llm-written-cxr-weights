# weights_diag_final.py
import numpy as np

def make_weights():
    """Return the six float32 parameter arrays used in practice pass 13."""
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
        side = blur * (coord > 0)
        k = (side - side[::-1, ::-1]) / side.sum()
        a[6+2*i, 0] = k
        a[7+2*i, 0] = -k
    a[14:16] = a[6:8]
    b[14:16] = -1/16

    def tap(out, inp, gain):
        c[out, inp, 1, 1] += gain

    def low(out, lo_ch, hi_ch, width, gain):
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

    for j, pos, neg in ((12, 6, 8), (13, 8, 6),
                        (18, 10, 12), (19, 12, 10)):
        c[j, pos:pos+2, :, :] = 1/9
        c[j, neg:neg+2, :, :] = -1/9
    c[24, 6:14, :, :] = 1/36

    for j, top, bottom in ((14, 6, 7), (15, 7, 6)):
        for row, edge in ((0, top), (2, bottom)):
            c[j, edge, row, :] = 16/3
            c[j, edge+8, row, :] = -16/3
        d[j] = -1

    yy, xx = np.mgrid[-1:2, -1:2]
    for j, coord in ((16, yy), (20, yy+xx), (22, yy-xx)):
        mid = (coord == 0).astype(np.float32)
        sides = (coord != 0).astype(np.float32)
        k = mid/mid.sum() - sides/sides.sum()
        c[j, 0] = k
        c[j+1, 0] = -k

    c[25, 4, :, :] = -16/9
    d[25] = 1
    c[27, 5, :, :] = -8/9
    d[27] = 1

    tap(28, 1, -1)
    d[28] = 1 - .33
    for i in (6, 7, 8, 9):
        tap(28, i, -.85)

    for i, gain in ((6, 1), (7, 1), (8, -.5), (9, -.5),
                    (0, -.125), (3, -1)):
        c[26, i, 1, :] = gain / 3
    c[29] = c[26]
    d[29] = -1/16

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
    whole = np.full((4, 4), 1/16, dtype=np.float32)

    f[0] = 4 * (lung - .50*upper - .25*lower)
    f[1] = -5 * lung
    f[2] = -1.8 * lung
    f[3] = 1.1 * lung
    f[4] = -3 * lung
    f[5] = lung
    f[6] = .75 * (lateral - upper)
    f[6] += 2 * whole
    f[7] = -4 * upper

    for j, gain in enumerate((-5, 1, -2, -2, -16, -16, -2, -2), 8):
        f[j] = gain * lung
    for j, gain in enumerate((-2, -2, -16, -16, -1, -1, -1, -1), 16):
        f[j] = gain * lung
    f[24] = 8 * lung

    base_minus_upper_field = np.zeros((4, 4), dtype=np.float32)
    base_minus_upper_field[2] = [.2, .5, .1, .2]
    base_minus_upper_field[1] = -base_minus_upper_field[2]
    f[25] = 2 * base_minus_upper_field
    f[27] = 2 * base_minus_upper_field
    f[14] -= 2 * base_minus_upper_field
    f[15] -= 2 * base_minus_upper_field

    f[26] = -64 * lung
    f[28] = 5 * lung
    f[29] = 64 * lung
    f[30] = 1.5 * (lateral - upper)
    f[31] = -1.5 * upper
    f[20:24] -= 16 * whole
    f[31] -= 8 * whole

    return {"conv1.weight": a, "conv1.bias": b,
            "conv2.weight": c, "conv2.bias": d,
            "fc.weight": f.reshape(1, 512),
            "fc.bias": np.array([3.5], dtype=np.float32)}
