# weights_examples_practice_v6.py
import numpy as np

def make_weights():
    """Return fixed, hand-designed weights for practice pass 6."""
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
    for j, (dy, dx) in enumerate(((1, 0), (1, .5), (1, -.5), (0, 1))):
        d = dy * y + dx * x
        hi, lo = win * (d > 0), win * (d < 0)
        k = hi / hi.sum() - lo / lo.sum()
        a[2 + 2*j, 0] = k
        a[3 + 2*j, 0] = -k

    small = np.zeros((5, 5))
    small[1:4, 1:4] = np.outer([1, 2, 1], [1, 2, 1]) / 16.
    a[10, 0] = small - box
    a[11, 0] = box - small
    ridge = np.outer([-.5, 0, 1, 0, -.5], [1, 2, 4, 2, 1]) / 10.
    for j, k in enumerate((ridge, -ridge, ridge.T, -ridge.T)):
        a[12 + j, 0] = k

    smooth = np.outer([1, 2, 1], [1, 2, 1]) / 16.
    levels = (.04, .12, .26, .53)
    for j, t in enumerate(levels):
        b[j, 1] = smooth
        bb[j] = t - 1
    for j, t in ((4, .27), (5, .62)):
        b[j, 1] = -smooth
        bb[j] = 1 - t
        for c in (2, 3, 8, 9):
            b[j, c] = -.65 * smooth

    def tangent(j):
        k = np.zeros((3, 3))
        if j == 3:
            k[:, 1] = [.25, .5, .25]
        else:
            slope = (0., -.5, .5)[j]
            for col, w in enumerate((.25, .5, .25)):
                row = 1. + slope * (col - 1)
                r = int(np.floor(row))
                u = row - r
                k[r, col] += w * (1 - u)
                if u > 0:
                    k[r + 1, col] += w * u
        return k

    for j in range(3):
        for p in range(2):
            o, c = 6 + 2*j + p, 2 + 2*j
            b[o, c + p] = .60 * tangent(j)
            b[o, c + 1 - p, 2, 1] = .40
            bb[o] = -.01

    # Pass 6: paired gate. A marking-free region gives identical
    # responses in these channels, including after max pooling.
    for o in (12, 13):
        b[o, 0] = .4 * smooth
        b[o, 2] = -.35 * smooth
        b[o, 3] = -.35 * smooth
        bb[o] = -.4 * .42
    b[12, 15] = .8 * tangent(3)
    b[12, 11] = .2 * smooth

    broad = np.outer([-.5, 1., -.5], [.25, .5, .25])
    for j, k in enumerate((broad, -broad)):
        b[14 + j, 0] = k
        bb[14 + j] = -.012

    strip = np.array([.25, .5, .25])
    for o, outer, inner in ((16, 0, 2), (17, 2, 0)):
        b[o, 0, :, outer] = strip
        b[o, 0, :, inner] = -strip
        for c in (2, 3):
            b[o, c] = -.25 * smooth
        bb[o] = -.045

    for p in range(2):
        b[18 + p, 10 + p] = smooth
        for c in (2, 3, 8, 9):
            b[18 + p, c] = -.12 * smooth
        b[20 + p, 12 + p] = tangent(0)
        bb[20 + p] = -.008

    for o, medial, lateral in ((22, 2, 0), (23, 0, 2)):
        b[o, 1, :, medial] = -strip
        b[o, 0, :, lateral] = -strip
        bb[o] = 1. - .055

    blob = np.array([[-.25, 0, -.25], [0, 1, 0], [-.25, 0, -.25]])
    for p in range(2):
        b[24 + p, 0] = (1 - 2*p) * blob
        for c in (12 + p, 14 + p):
            b[24 + p, c] = -.30 * smooth
        bb[24 + p] = -.012

    density = np.array([[0, 0, 0, 0],
                        [.035, .190, .150, .035],
                        [.080, .250, .160, .100],
                        [0, 0, 0, 0]])
    texture = np.array([[0, 0, 0, 0],
                        [.110, .170, .150, .110],
                        [.115, .100, .115, .130],
                        [0, 0, 0, 0]])
    l0, l1, l2, l3 = levels
    rise, fall = 1. / (l1 - l0), 1. / (l3 - l2)
    for j, coeff in enumerate((rise, -rise, -fall, fall)):
        f[j] = -2.4 * coeff * density
    f[4], f[5] = 4. * density, -4. * density

    for j, w in enumerate((-5., -4., -4.)):
        f[6 + 2*j : 8 + 2*j] = w * texture

    # A local marking response of .02 throughout the weighted area
    # contributes .4 logit; the gate by itself contributes nothing.
    f[12] = 20. * density
    f[13] = -20. * density
    for start, w in ((14, -8.), (18, 14.), (20, -7.), (24, 4.)):
        f[start:start + 2] = w * texture

    f[16, 1:3, 0] = [-4.5, -5.5]
    f[17, 1:3, 3] = [-4.5, -5.5]
    f[22, 1, 1], f[22, 2, 1] = -2., -4.
    f[23, 1, 2], f[23, 2, 2] = -2., -6.

    bases = np.array([[0, 0, 0, 0],
                      [0, 0, 0, 0],
                      [.13, .27, .12, .13],
                      [.06, .14, .08, .07]])
    strengths = ([14., 18., 18., 14.],
                 [4., 12., 7., 16.],
                 [16., 7., 12., 4.])
    for j, slope in enumerate((0., .5, -.5)):
        upper = np.zeros((3, 3))
        lower = np.zeros((3, 3))
        gap = 2. if j == 0 else 1.
        for col, w in enumerate((.25, .5, .25)):
            mid = 1. + slope * (col - 1)
            for strip_map, row in ((upper, mid - gap/2),
                                   (lower, mid + gap/2)):
                r = int(np.floor(row))
                u = row - r
                strip_map[r, col] += w * (1 - u)
                if u > 0:
                    strip_map[r + 1, col] += w * u
        for p, t in enumerate((.025, .250)):
            o = 26 + 2*j + p
            b[o, 1] = -lower
            b[o, 0] = -upper
            bb[o] = 1 - t
        f[26 + 2*j] = -bases * strengths[j]
        f[27 + 2*j] = bases * strengths[j]

    ref = np.zeros((4, 4))
    ref[3, 1:3] = [.55, .45]
    gain, nominal = 4., .24
    f[0] += gain * nominal * rise * ref
    f[1] -= gain * nominal * rise * ref
    f[4] -= gain * ref
    f[5] += gain * ref
    bias = 1.3 + np.log(2.) + gain * nominal * ref.sum() + .20 + .40

    return {
        "conv1.weight": a, "conv1.bias": ab,
        "conv2.weight": b, "conv2.bias": bb,
        "fc.weight": f.reshape(1, 512),
        "fc.bias": np.array([bias], dtype=np.float32),
    }
