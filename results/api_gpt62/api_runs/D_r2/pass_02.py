# weights_examples_practice_v2.py
import numpy as np


def make_weights():
    dtype = np.float32
    a = np.zeros((16, 1, 5, 5), dtype=dtype)
    b = np.zeros(16, dtype=dtype)
    c = np.zeros((32, 16, 3, 3), dtype=dtype)
    d = np.zeros(32, dtype=dtype)
    f = np.zeros((32, 4, 4), dtype=dtype)
    bias = 0.0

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
    for j, k in enumerate([broad, broad.T]):
        for p, sign in enumerate([1.0, -1.0]):
            i = 20 + 2*j + p
            c[i, 0] = 0.5*sign*k
            c[i, 1] = -0.5*sign*k

    along = tangent_kernel(0, 1)
    for p in range(2):
        c[24+p, 10+p] = along
        c[24+p, 12] -= 0.22*along
        c[24+p, 13] -= 0.22*along
        d[24+p] = -0.004

        c[26+p, 14+p] = avg
        c[26+p, 10+p] -= 0.65*avg
        d[26+p] = -0.006

    # Four hinges of the same scalar intensity. Using the same scalar
    # matters: max pooling commutes with each of its monotone hinges.
    # Midrange = (bright max + bright min) / 2
    #          = (h0 + 1 - h1) / 2 away from conv padding.
    for i, cutoff in enumerate([0.20, 0.80, 0.04, 0.16], start=28):
        c[i, 0] = 0.5 * avg
        c[i, 1] = -0.5 * avg
        d[i] = 0.5 - cutoff

    def region(row1, row2):
        m = np.zeros((4, 4), dtype=dtype)
        m[1], m[2] = row1, row2
        return m / m.sum()

    air = region([0.65, 1.5, 1.1, 0.65],
                 [0.85, 1.4, 0.6, 0.85])
    ribs = region([1.1, 1.0, 0.85, 1.1],
                  [1.2, 1.0, 0.65, 1.2])
    field = region([0.7, 1.2, 1.0, 0.7],
                   [0.9, 1.2, 0.65, 0.9])

    air_gain = -5.0
    for i, coef in enumerate([1/0.28, -1/0.28, -1/0.125, 1/0.125]):
        f[i] += air_gain * coef * air
    bias -= air_gain * 0.50

    edge_gain = -23.0
    for j, fraction in enumerate([0.30, 0.29, 0.29, 0.12]):
        for p in range(2):
            i = 4 + 2*j + p
            m = edge_gain * fraction * 0.5 * ribs
            f[i] += m
            f[i+8] -= m
    bias -= edge_gain * 0.040

    broad_gain = -12.0
    for j, fraction in enumerate([0.80, 0.20]):
        for p in range(2):
            f[20+2*j+p] += broad_gain * fraction * 0.5 * ribs
    bias -= broad_gain * 0.040

    fine_gain = -10.0
    spot_gain = 7.0
    for p in range(2):
        f[24+p] += fine_gain * 0.5 * ribs
        f[26+p] += spot_gain * 0.5 * field
    bias -= fine_gain * 0.025
    bias -= spot_gain * 0.018

    # For gray values in [0.20, 0.80], this cue is gray - neutral.
    # Above 0.80 it saturates, and below 0.16 it fades toward zero
    # in the black background. Centering is thus local to tissue,
    # rather than subtracting a constant even in empty cells.
    def add_density(mask, gain, neutral):
        f[28] += gain * mask
        f[29] -= gain * mask
        offset = gain * (neutral - 0.20) / (0.16 - 0.04)
        f[30] -= offset * mask
        f[31] += offset * mask

    chest = region([0.9, 1.2, 1.0, 0.9],
                   [1.0, 1.1, 0.5, 1.0])
    abdomen = np.zeros((4, 4), dtype=dtype)
    abdomen[3, 1:3] = 0.5
    add_density(chest, 10.0, 0.48)
    add_density(abdomen, -7.0, 0.68)

    bias -= 1.0

    return {
        "conv1.weight": a,
        "conv1.bias": b,
        "conv2.weight": c,
        "conv2.bias": d,
        "fc.weight": f.reshape(1, 512),
        "fc.bias": np.array([bias], dtype=dtype),
    }
