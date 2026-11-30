# weights_examples_practice_v11.py
import numpy as np


def make_weights():
    """Return the six deterministic WrittenCNN parameter arrays."""
    dt = np.float32
    a = np.zeros((16, 1, 5, 5), dtype=dt)
    b = np.zeros(16, dtype=dt)
    c = np.zeros((32, 16, 3, 3), dtype=dt)
    d = np.zeros(32, dtype=dt)
    f = np.zeros((32, 4, 4), dtype=dt)

    v = np.array([1, 4, 6, 4, 1], dtype=dt) / 16
    a[0, 0] = np.outer(v, v)
    a[1, 0] = -a[0, 0]
    b[1] = 1.0

    y, x = np.mgrid[-2:3, -2:3]
    window = np.exp(-(y*y + x*x) / 6.0)
    normals = [(1, 0), (1, -0.5), (1, 0.5), (0, 1)]
    for j, (ny, nx) in enumerate(normals):
        k = (ny*y + nx*x) * window
        k = k / np.maximum(k, 0).sum()
        a[2+2*j, 0] = k
        a[3+2*j, 0] = -k

    cap = 0.12
    a[10:16] = a[2:8]
    b[10:16] = -cap

    u = np.array([1, 2, 1], dtype=dt) / 4
    avg = np.outer(u, u)
    for i, cutoff in enumerate([0.56, 0.28, 0.16, 0.035]):
        c[i, 1] = avg
        d[i] = cutoff - 1.0

    def tangent_kernel(dy, dx):
        k = np.zeros((3, 3), dtype=dt)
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
            c[i, 2+2*j+p] = k
            c[i, cross] -= 0.14*k
            c[i, cross+1] -= 0.14*k
            c[i, 0] -= 0.02*k
            d[i] = -0.004
            if j != 3:
                c[i+8] = c[i]
                d[i+8] = d[i] - 0.14

    def strip(slope, displacement):
        k = np.zeros((3, 3), dtype=dt)
        for col in range(3):
            pos = 1 + displacement + slope*(col-1)
            pos = min(2.0, max(0.0, pos))
            for row in range(3):
                k[row, col] = u[col] * max(0.0, 1-abs(row-pos))
        return k

    for out, orient, halfwidth, dark in [
        (20, 0, 0.75, False),
        (21, 1, 0.75, False),
        (26, 2, 0.75, False),
        (27, 0, 1.00, True),
    ]:
        slope = tangents[orient][0]
        upper_ch = 2 + 2*orient + int(dark)
        lower_ch = 2 + 2*orient + int(not dark)
        for ch, delta in [(upper_ch, -halfwidth), (lower_ch, halfwidth)]:
            k = strip(slope, delta)
            c[out, ch] += k
            c[out, ch+8] -= k
        d[out] = -(cap + 0.005)

    diff = np.array([-1, 0, 1], dtype=dt)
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

    for i, cutoff in [(18, 0.55), (19, 0.82), (28, 0.20),
                      (29, 0.80), (30, 0.04), (31, 0.16)]:
        c[i, 0] = 0.5 * avg
        c[i, 1] = -0.5 * avg
        d[i] = 0.5 - cutoff

    def region(row1, row2):
        m = np.zeros((4, 4), dtype=dt)
        m[1], m[2] = row1, row2
        return m / m.sum()

    def foreground_offset(mask, offset):
        w = (offset / (0.16 - 0.04)) * mask
        f[30] += w
        f[31] -= w

    def add_air(mask, gain):
        coefs = [1/0.28, -1/0.28, -1/0.125, 1/0.125]
        for i, coef in enumerate(coefs):
            f[i] += gain * coef * mask
        foreground_offset(mask, -gain * 0.50)

    air = region([0.65, 1.5, 1.1, 0.65],
                 [0.85, 1.4, 0.6, 0.85])
    ribs = region([1.1, 1.0, 0.85, 1.1],
                  [1.2, 1.0, 0.65, 1.2])
    add_air(air, -5.0)

    air_difference = np.zeros((4, 4), dtype=dt)
    air_difference[1] = [0.25, 0.40, 0.10, 0.25]
    air_difference[2] = -air_difference[1]
    add_air(air_difference, 2.5)

    edge_gain = -23.0
    for j, fraction in enumerate([0.30, 0.29, 0.29, 0.12]):
        for p in range(2):
            i = 4 + 2*j + p
            m = edge_gain * fraction * 0.5 * ribs
            f[i] += m
            if j != 3:
                f[i+8] -= m
    foreground_offset(ribs, -edge_gain * 0.040)

    band_gain = -65.0
    for i in [20, 21, 26, 27]:
        f[i] += 0.25 * band_gain * ribs
    foreground_offset(ribs, -band_gain * 0.015)

    bone_reference = np.zeros((4, 4), dtype=dt)
    bone_reference[0, 1:3] = 0.25
    bone_reference[3, 1:3] = 0.25
    ref_gain = -0.5 * band_gain
    for i in [20, 21, 26]:
        f[i] += (ref_gain / 3.0) * bone_reference
    foreground_offset(bone_reference, -ref_gain * 0.015)

    heart_gain = -32.0
    for side in range(2):
        m = np.zeros((4, 4), dtype=dt)
        col = 1 + side
        m[1, col] = 0.5 * 0.20
        m[2, col] = 0.5 * 0.80
        f[22+side] += heart_gain * m
        foreground_offset(m, -heart_gain * 0.025)

    # Pass 11 addition: look for outward-bright steps at the wall,
    # not the inward-bright steps appropriate at the heart.
    wall_gain = -24.0
    for ch, col in [(23, 0), (22, 3)]:
        m = np.zeros((4, 4), dtype=dt)
        m[1:3, col] = 0.25
        f[ch] += wall_gain * m
        foreground_offset(m, -wall_gain * 0.025)

    base_gain = -24.0
    for side, side_weight in enumerate([0.60, 0.40]):
        m = np.zeros((4, 4), dtype=dt)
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
    abdomen = np.zeros((4, 4), dtype=dt)
    abdomen[3, 1:3] = 0.5
    add_density(chest, 10.0, 0.48)
    add_density(abdomen, -3.5, 0.68)

    internal = region([0.0, 0.10, 0.15, 0.0],
                      [0.0, 0.25, 0.50, 0.0])
    soft_gain = -18.0
    f[18] += soft_gain * internal
    f[19] -= soft_gain * internal
    foreground_offset(internal, -soft_gain * 0.05)

    return {
        "conv1.weight": a,
        "conv1.bias": b,
        "conv2.weight": c,
        "conv2.bias": d,
        "fc.weight": f.reshape(1, 512),
        "fc.bias": np.array([-0.5], dtype=dt),
    }
