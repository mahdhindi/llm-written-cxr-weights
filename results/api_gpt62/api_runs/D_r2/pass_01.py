# weights_examples_practice_v1.py
import numpy as np
import math


def make_weights():
    dtype = np.float32
    a = np.zeros((16, 1, 5, 5), dtype=dtype)
    b = np.zeros(16, dtype=dtype)
    c = np.zeros((32, 16, 3, 3), dtype=dtype)
    d = np.zeros(32, dtype=dtype)
    f = np.zeros((32, 4, 4), dtype=dtype)
    bias = 0.0

    # Brightness and complement.
    v = np.array([1, 4, 6, 4, 1], dtype=dtype) / 16
    smooth = np.outer(v, v)
    a[0, 0] = smooth
    a[1, 0] = -smooth
    b[1] = 1.0

    # Signed, smoothed steps. Directions here are contour normals
    # in (row, column) coordinates.
    y, x = np.mgrid[-2:3, -2:3]
    normals = [(1, 0), (1, -0.5), (1, 0.5), (0, 1)]
    window = np.exp(-(y*y + x*x) / 6.0)
    for j, (ny, nx) in enumerate(normals):
        k = (ny*y + nx*x) * window
        k = k / np.maximum(k, 0).sum()
        a[2 + 2*j, 0] = k
        a[3 + 2*j, 0] = -k

    # Fine line curvature: broad average along the line, second
    # difference across it. Spots use a narrower center in both axes.
    across = np.array([-0.5, 0, 1, 0, -0.5], dtype=dtype)
    line = np.outer(across, v)
    narrow = np.array([0, 0.2, 0.6, 0.2, 0], dtype=dtype)
    spot = np.outer(narrow, narrow) - np.ones((5, 5), dtype=dtype) / 25
    spot /= np.maximum(spot, 0).sum()
    for j, k in enumerate([line, line.T, spot]):
        a[10 + 2*j, 0] = k
        a[11 + 2*j, 0] = -k

    # Tent with a flat top for dark-but-not-black interspaces.
    # Each channel computes (cutoff - local floor)_+.
    u = np.array([1, 2, 1], dtype=dtype) / 4
    avg = np.outer(u, u)
    for i, cutoff in enumerate([0.56, 0.28, 0.16, 0.035]):
        c[i, 1] = avg
        d[i] = cutoff - 1.0

    # Three samples along a contour tangent; interpolate a shallow
    # slant between adjacent rows of the 3x3 kernel.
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

    # Broad line curvature. The local midrange is
    # (h0 + 1 - h1)/2; the constant cancels in a zero-sum kernel.
    broad = np.outer(np.array([-0.5, 1, -0.5], dtype=dtype), u)
    for j, k in enumerate([broad, broad.T]):
        for p, sign in enumerate([1.0, -1.0]):
            i = 20 + 2*j + p
            c[i, 0] = 0.5*sign*k
            c[i, 1] = -0.5*sign*k

    # Fine rib and non-rib detail.
    along = tangent_kernel(0, 1)
    for p in range(2):
        c[24+p, 10+p] = along
        c[24+p, 12] -= 0.22*along
        c[24+p, 13] -= 0.22*along
        d[24+p] = -0.004

        c[26+p, 14+p] = avg
        c[26+p, 10+p] -= 0.65*avg
        d[26+p] = -0.006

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

    # Every term is gain * (regional cue - assumed crossover).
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

    return {
        "conv1.weight": a,
        "conv1.bias": b,
        "conv2.weight": c,
        "conv2.bias": d,
        "fc.weight": f.reshape(1, 512),
        "fc.bias": np.array([bias], dtype=dtype),
    }
