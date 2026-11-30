# weights_examples_practice_v2.py
import numpy as np

def make_weights():
    """Return fixed, hand-designed weights for practice pass 2."""
    a = np.zeros((16, 1, 5, 5), dtype=np.float32)
    ab = np.zeros(16, dtype=np.float32)
    b = np.zeros((32, 16, 3, 3), dtype=np.float32)
    bb = np.zeros(32, dtype=np.float32)
    f = np.zeros((32, 4, 4), dtype=np.float32)

    box = np.full((5, 5), 1.0 / 25)
    a[0, 0] = box
    a[1, 0] = -box
    ab[1] = 1.0

    y, x = np.mgrid[-2:3, -2:3]
    win = np.outer([1, 2, 2, 2, 1], [1, 2, 2, 2, 1])
    normals = [(1, 0), (1, 0.5), (1, -0.5), (0, 1)]
    for j, (dy, dx) in enumerate(normals):
        d = dy * y + dx * x
        hi = win * (d > 0)
        lo = win * (d < 0)
        k = hi / hi.sum() - lo / lo.sum()
        a[2 + 2*j, 0] = k
        a[3 + 2*j, 0] = -k

    small = np.zeros((5, 5))
    small[1:4, 1:4] = np.outer([1, 2, 1], [1, 2, 1]) / 16.0
    a[10, 0] = small - box
    a[11, 0] = box - small
    ridge = np.outer([-0.5, 0, 1, 0, -0.5], [1, 2, 4, 2, 1]) / 10.0
    for j, k in enumerate((ridge, -ridge, ridge.T, -ridge.T)):
        a[12 + j, 0] = k

    smooth = np.outer([1, 2, 1], [1, 2, 1]) / 16.0
    levels = (0.04, 0.12, 0.26, 0.53)
    for j, t in enumerate(levels):
        b[j, 1] = smooth
        bb[j] = t - 1.0

    for j, t in ((4, 0.27), (5, 0.62)):
        b[j, 1] = -smooth
        bb[j] = 1.0 - t
        for c in (2, 3, 8, 9):
            b[j, c] = -0.65 * smooth

    def tangent(j):
        k = np.zeros((3, 3))
        if j == 3:
            k[:, 1] = [0.25, 0.5, 0.25]
        else:
            slope = (0.0, -0.5, 0.5)[j]
            for col, w in enumerate((0.25, 0.5, 0.25)):
                row = 1.0 + slope * (col - 1)
                r = int(np.floor(row))
                u = row - r
                k[r, col] += w * (1.0 - u)
                if u > 0:
                    k[r + 1, col] += w * u
        return k

    for j in range(4):
        for p in range(2):
            o = 6 + 2*j + p
            c = 2 + 2*j
            b[o, c + p] = 0.60 * tangent(j)
            r, s = (1, 2) if j == 3 else (2, 1)
            b[o, c + 1 - p, r, s] = 0.40
            bb[o] = -0.01

    broad = np.outer([-0.5, 1.0, -0.5], [0.25, 0.5, 0.25])
    for j, k in enumerate((broad, -broad, broad.T, -broad.T)):
        b[14 + j, 0] = k
        bb[14 + j] = -0.012

    for p in range(2):
        b[18 + p, 10 + p] = smooth
        for c in (2, 3, 8, 9):
            b[18 + p, c] = -0.12 * smooth

    for j in range(4):
        b[20 + j, 12 + j] = tangent(0 if j < 2 else 3)
        bb[20 + j] = -0.008

    blob = np.array([[-0.25, 0, -0.25],
                     [0, 1, 0],
                     [-0.25, 0, -0.25]])
    for p in range(2):
        b[24 + p, 0] = (1 - 2*p) * blob
        for c in (12 + p, 14 + p):
            b[24 + p, c] = -0.30 * smooth
        bb[24 + p] = -0.012

    density = np.array([[0, 0, 0, 0],
                        [.035, .190, .150, .035],
                        [.080, .250, .160, .100],
                        [0, 0, 0, 0]])
    texture = np.array([[0, 0, 0, 0],
                        [.110, .170, .150, .110],
                        [.115, .100, .115, .130],
                        [0, 0, 0, 0]])

    l0, l1, l2, l3 = levels
    rise = 1.0 / (l1 - l0)
    fall = 1.0 / (l3 - l2)
    for j, coeff in enumerate((rise, -rise, -fall, fall)):
        f[j] = -2.4 * coeff * density
    f[4] = 4.0 * density
    f[5] = -4.0 * density

    for j, w in enumerate((-5.0, -4.0, -4.0, 3.0)):
        f[6 + 2*j : 8 + 2*j] = w * texture
    f[14:16] = -8.0 * texture
    f[16:18] = 1.5 * texture
    f[18:20] = 14.0 * texture
    f[20:22] = -7.0 * texture
    f[22:24] = 2.0 * texture
    f[24:26] = 4.0 * texture

    # Pass 2: upper and lower sample strips. For a slant, the strips
    # follow parallel lines one feature-map pixel apart within a 3x3 box.
    bases = np.array([[0, 0, 0, 0],
                      [0, 0, 0, 0],
                      [.13, .27, .12, .13],
                      [.06, .14, .08, .07]])
    for j, slope in enumerate((0.0, 0.5, -0.5)):
        upper = np.zeros((3, 3))
        lower = np.zeros((3, 3))
        gap = 2.0 if j == 0 else 1.0
        for col, w in enumerate((0.25, 0.5, 0.25)):
            mid = 1.0 + slope * (col - 1)
            for strip, row in ((upper, mid - gap/2),
                               (lower, mid + gap/2)):
                r = int(np.floor(row))
                u = row - r
                strip[r, col] += w * (1.0 - u)
                if u > 0:
                    strip[r + 1, col] += w * u

        # 1-h[1] is the dark end; h[0] is the bright end.
        # Identical spatial operators in a pair allow exact capping
        # even though max pooling occurs before the final subtraction.
        for p, threshold in enumerate((0.025, 0.250)):
            o = 26 + 2*j + p
            b[o, 1] = -lower
            b[o, 0] = -upper
            bb[o] = 1.0 - threshold

        if j == 0:
            strength = np.array([14., 18., 18., 14.])
        elif j == 1:
            strength = np.array([4., 12., 7., 16.])
        else:
            strength = np.array([16., 7., 12., 4.])
        f[26 + 2*j] = -bases * strength
        f[27 + 2*j] = bases * strength

    return {
        "conv1.weight": a, "conv1.bias": ab,
        "conv2.weight": b, "conv2.bias": bb,
        "fc.weight": f.reshape(1, 512),
        "fc.bias": np.array([1.3], dtype=np.float32),
    }
