# weights_examples_practice_v4.py
import numpy as np


def make_weights():
    dtype = np.float32
    a = np.zeros((16, 1, 5, 5), dtype=dtype)
    b = np.zeros(16, dtype=dtype)
    c = np.zeros((32, 16, 3, 3), dtype=dtype)
    d = np.zeros(32, dtype=dtype)
    f = np.zeros((32, 4, 4), dtype=dtype)

    v = np.array([1, 4, 6, 4, 1], dtype=dtype) / 16
    smooth = np.outer(v, v)
    a[0, 0] = smooth
    a[1, 0] = -smooth
    b[1] = 1.0

    y, x = np.mgrid[-2:3, -2:3]
    normals = [(1, 0), (1, -0.5), (1, 0.5), (0, 1)]
    window = np.exp(-(y*y + x*x) / 6.0)
    for j, (ny, nx) in enumerate(normals):
        k = (ny*y + nx*x) * window
        k = k / np.maximum(k, 0).sum()
        a[2 + 2*j, 0] = k
        a[3 + 2*j, 0] = -k

    across = np.array([-0.5, 0, 1, 0, -0.5], dtype=dtype)
    line = np.outer(across, v)
    narrow = np.array([0, 0.2, 0.6, 0.2, 0], dtype=dtype)
    spot = np.outer(narrow, narrow) - np.ones((5, 5), dtype=dtype) / 25
    spot /= np.maximum(spot, 0).sum()
    for j, k in enumerate([line, line.T, spot]):
        a[10 + 2*j, 0] = k
        a[11 + 2*j, 0] = -k

    u = np.array([1, 2, 1], dtype=dtype) / 4
    avg = np.outer(u, u)
    for i, cutoff in enumerate([0.56, 0.28, 0.16, 0.035]):
        c[i, 1] = avg
        d[i] = cutoff - 1.0

    def tangent_kernel(dy, dx):
        k = np.zeros((3, 3), dtype=dtype)
        for t, w in [(-1, 0.25), (0, 0.50), (1, 0.25)]:
            cy, cx = 1 + t*dy, 1 + t*dx
            for i in range(3):
                for j in range(3):
                    k[i, j] += (w * max(0.0, 1-abs(i-cy))
                                  * max(0.0, 1-abs(j-cx)))
        return k

    tangents = [(0, 1), (0.5, 1), (-0.5, 1), (1, 0)]
    for j, tangent in enumerate(tangents):
        k = tangent_kernel(*tangent)
        cross = 8 if j != 3 else 2
        for p in range(2):
            i = 4 + 2*j + p
            c[i, 2 + 2*j + p] = k
            c[i, cross] -= 0.14*k
            c[i, cross + 1] -= 0.14*k
            c[i, 0] -= 0.02*k
            d[i] = -0.004
            c[i + 8] = c[i]
            d[i + 8] = d[i] - 0.14

    broad = np.outer(np.array([-0.5, 1, -0.5], dtype=dtype), u)
    for p, sign in enumerate([1.0, -1.0]):
        c[20+p, 0] = 0.5*sign*broad
        c[20+p, 1] = -0.5*sign*broad

    diff = np.array([-1, 0, 1], dtype=dtype)
    down = np.outer(diff, u)
    right = down.T
    for side, inward in enumerate([1.0, -1.0]):
        i = 22 + side
        c[i, 0] = inward * right
        opposed_x = 9 if side == 0 else 8
        c[i, opposed_x] = -0.40 * np.abs(right) / 2
        d[i] = -0.065

        j = 24 + side
        c[j, 0] = 0.80*down + 0.20*inward*right
        c[j, 3] = -0.32 * np.abs(down) / 2
        c[j, opposed_x] = -0.08 * np.abs(right) / 2
        d[j] = -0.075

    for p in range(2):
        c[26+p, 14+p] = avg
        c[26+p, 10+p] -= 0.65*avg
        d[26+p] = -0.006

    for i, cutoff in enumerate([0.20, 0.80, 0.04, 0.16], start=28):
        c[i, 0] = 0.5 * avg
        c[i, 1] = -0.5 * avg
        d[i] = 0.5 - cutoff

    def region(row1, row2):
        m = np.zeros((4, 4), dtype=dtype)
        m[1], m[2] = row1, row2
        return m / m.sum()

    def foreground_offset(mask, offset):
        # Same local gray statistic and max pool in both channels.
        # Their difference / 0.12 approximates foreground coverage.
        w = (offset / (0.16 - 0.04)) * mask
        f[30] += w
        f[31] -= w

    air = region([0.65, 1.5, 1.1, 0.65],
                 [0.85, 1.4, 0.6, 0.85])
    ribs = region([1.1, 1.0, 0.85, 1.1],
                  [1.2, 1.0, 0.65, 1.2])
    field = region([0.7, 1.2, 1.0, 0.7],
                   [0.9, 1.2, 0.65, 0.9])

    air_gain = -5.0
    for i, coef in enumerate([1/0.28, -1/0.28, -1/0.125, 1/0.125]):
        f[i] += air_gain * coef * air
    foreground_offset(air, -air_gain * 0.50)

    edge_gain = -23.0
    for j, fraction in enumerate([0.30, 0.29, 0.29, 0.12]):
        for p in range(2):
            i = 4 + 2*j + p
            m = edge_gain * fraction * 0.5 * ribs
            f[i] += m
            f[i+8] -= m
    foreground_offset(ribs, -edge_gain * 0.040)

    broad_horizontal_gain = -12.0 * 0.80
    spot_gain = 7.0
    for p in range(2):
        f[20+p] += broad_horizontal_gain * 0.5 * ribs
        f[26+p] += spot_gain * 0.5 * field
    foreground_offset(ribs, -broad_horizontal_gain * 0.040)
    foreground_offset(field, -spot_gain * 0.018)

    heart_gain = -32.0
    for side in range(2):
        m = np.zeros((4, 4), dtype=dtype)
        col = 1 + side
        m[1, col] = 0.5 * 0.20
        m[2, col] = 0.5 * 0.80
        f[22+side] += heart_gain * m
        foreground_offset(m, -heart_gain * 0.025)

    base_gain = -24.0
    for side, side_weight in enumerate([0.60, 0.40]):
        m = np.zeros((4, 4), dtype=dtype)
        outer, inner = (0, 1) if side == 0 else (3, 2)
        for row, row_weight in [(2, 0.65), (3, 0.35)]:
            m[row, outer] = side_weight * row_weight * 0.55
            m[row, inner] = side_weight * row_weight * 0.45
        f[24+side] += base_gain * m
        foreground_offset(m, -base_gain * 0.035)

    def add_density(mask, gain, neutral):
        f[28] += gain * mask
        f[29] -= gain * mask
        foreground_offset(mask, -gain * (neutral - 0.20))

    chest = region([0.9, 1.2, 1.0, 0.9],
                   [1.0, 1.1, 0.5, 1.0])
    abdomen = np.zeros((4, 4), dtype=dtype)
    abdomen[3, 1:3] = 0.5
    add_density(chest, 10.0, 0.48)
    add_density(abdomen, -7.0, 0.68)

    return {
        "conv1.weight": a,
        "conv1.bias": b,
        "conv2.weight": c,
        "conv2.bias": d,
        "fc.weight": f.reshape(1, 512),
        "fc.bias": np.array([-1.0], dtype=dtype),
    }
