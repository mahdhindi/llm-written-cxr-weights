# weights_examples.py
import numpy as np
import math


def make_weights():
    """Return fixed cross-correlation kernels and a fixed spatial readout."""
    w = np.zeros((16, 1, 5, 5), dtype=np.float64)
    b = np.zeros(16, dtype=np.float64)
    u = np.zeros((32, 16, 3, 3), dtype=np.float64)
    d = np.zeros(32, dtype=np.float64)
    v = np.zeros((32, 4, 4), dtype=np.float64)

    def unit(k):
        return k / k.sum()

    def contrast(a, z):
        # Difference with unit positive mass, unit negative mass, zero DC.
        k = unit(a) - unit(z)
        return k / np.maximum(k, 0.0).sum()

    y, x = np.mgrid[-2:3, -2:3]
    r2 = x*x + y*y
    smooth = unit(np.exp(-r2 / (2.0 * 1.05**2)))

    w[0, 0] = smooth
    w[1, 0] = -smooth
    b[1] = 1.0
    w[2, 0] = smooth
    b[2] = -0.64
    w[3, 0] = -smooth
    b[3] = 0.14

    # Angles describe the line tangent, in coordinates with y down.
    angles = (0.0, -math.pi/4, math.pi/4, math.pi/2)
    for j, theta in enumerate(angles):
        t = x*math.cos(theta) + y*math.sin(theta)
        n = -x*math.sin(theta) + y*math.cos(theta)
        k = n * np.exp(-0.5*((n/1.12)**2 + (t/1.6)**2))
        k /= np.maximum(k, 0.0).sum()
        w[4+2*j, 0] = k
        w[5+2*j, 0] = -k

    spot = contrast(np.exp(-r2/(2*0.72**2)), np.exp(-r2/(2*1.7**2)))
    stripe = contrast(
        np.exp(-0.5*((x/1.6)**2 + (y/0.70)**2)),
        np.exp(-0.5*((x/1.6)**2 + (y/1.85)**2)),
    )
    w[12, 0], w[13, 0] = spot, -spot
    w[14, 0], w[15, 0] = stripe, -stripe

    # All readout masks sum to one, so gains below multiply regional means.
    lung = unit(np.array([
        [0,    0,    0,    0],
        [0.64, 1.00, 0.96, 0.64],
        [0.86, 1.06, 0.65, 0.88],
        [0,    0,    0,    0],
    ]))
    ribs = unit(np.array([
        [0,    0,    0,    0],
        [0.86, 1.00, 0.98, 0.86],
        [1.00, 1.00, 0.70, 1.00],
        [0,    0,    0,    0],
    ]))
    reference = unit(np.array([
        [0, 0,    0,    0],
        [0, 0.85, 0.95, 0],
        [0, 1.00, 1.20, 0],
        [0, 0,    0,    0],
    ]))

    blur = np.outer([0.25, 0.50, 0.25], [0.25, 0.50, 0.25])
    center = np.zeros((3, 3))
    center[1, 1] = 1.0

    def gate(c, strength=1.0):
        u[c, 2] -= strength * blur
        u[c, 3] -= 1.5 * strength * blur

    def cap_pair(c, cap, gain, mask):
        # ReLU(z) - ReLU(z-cap) clips to [0,cap]. Both hinges
        # select the same maximum z in the following max-pool.
        u[c+1] = u[c]
        d[c+1] = d[c] - cap
        v[c] = gain * mask
        v[c+1] = -gain * mask

    # Piecewise-linear vote on 1 - local average of pooled inverse light.
    # The slope changes are the coefficients of the ReLU hinge basis.
    knots = np.array([0.04, 0.16, 0.31, 0.52, 0.66, 0.82])
    votes = np.array([0.0, -1.0, -1.0, 0.90, 0.65, 0.0])
    slopes = np.r_[0.0, np.diff(votes)/np.diff(knots), 0.0]
    for c, knot in enumerate(knots):
        u[c, 1] = -blur
        d[c] = 1.0 - knot
        v[c] = (slopes[c+1] - slopes[c]) * lung

    u[6, 0] = blur
    d[6] = -0.54
    cap_pair(6, 0.28, -1.6, reference)

    yy, xx = np.mgrid[-1:2, -1:2]
    orthogonal = (3, 2, 1, 0)
    direction_gain = (0.42, 0.27, 0.27, 0.04)
    for j, theta in enumerate(angles):
        t = xx*math.cos(theta) + yy*math.sin(theta)
        n = -xx*math.sin(theta) + yy*math.cos(theta)
        along = np.exp(-0.5*(t/1.15)**2)
        on_line = np.abs(n) < 0.30
        line = unit(along * on_line)
        flank = unit(along * (~on_line))

        # Edge evidence consistent along a short line, in either polarity.
        c = 8 + 2*j
        p = 4 + 2*j
        q = 4 + 2*orthogonal[j]
        for offset in (0, 1):
            u[c, p+offset] += line
            u[c, q+offset] -= 0.55*line
        gate(c, 0.9)
        cap_pair(c, 0.105, -13.0*direction_gain[j], ribs)

        # Broader band contrast, using the midpoint of the local light
        # maximum and minimum. The constant in this midpoint cancels
        # against the zero-sum line-minus-flank stencil in the interior.
        k = line - flank
        for i, sign in enumerate((1.0, -1.0)):
            c = 16 + 2*j + i
            u[c, 0] = 0.5*sign*k
            u[c, 1] = -0.5*sign*k
            gate(c, 1.15)
            v[c] = -8.0*direction_gain[j]*ribs

    for c, src in ((24, 12), (26, 14)):
        u[c, src] = blur
        u[c, src+1] = blur
        gate(c, 0.95)
        cap_pair(c, 0.095, -4.0, ribs)

    ring = unit(np.ones((3, 3)) - center)
    for c, sign in ((28, 1.0), (29, -1.0)):
        k = sign*(center - ring)
        u[c, 0] = 0.5*k
        u[c, 1] = -0.5*k
        for p in range(4, 12):
            u[c, p] -= (0.32/4.0)*blur
        u[c, 12] -= 0.45*blur
        u[c, 13] -= 0.45*blur
        gate(c, 1.0)
        v[c] = 4.0*lung

    # Mid-gray or lighter interspaces without much directional modulation.
    u[30, 1] = -blur
    d[30] = 1.0 - 0.39
    for p in range(4, 12):
        u[30, p] -= (1.3/4.0)*blur
    gate(30, 3.0)
    cap_pair(30, 0.13, 3.6, lung)

    # Hypothetical decision boundary, in normalized feature units.
    # First term: neutral gray-level vote. Other values denote regional
    # mean contrast/excess, with directional banks averaged by their gains
    # and complementary ridge/valley polarities summed.
    borderline = (
        0.0
        - 1.6*0.055
        - 13.0*0.018
        - 8.0*0.024
        - 4.0*0.009
        - 4.0*0.014
        + 4.0*0.005
        + 3.6*0.034
    )
    logit_scale = 3.0
    return {
        "conv1.weight": w.astype(np.float32),
        "conv1.bias": b.astype(np.float32),
        "conv2.weight": u.astype(np.float32),
        "conv2.bias": d.astype(np.float32),
        "fc.weight": (logit_scale*v).reshape(1, 512).astype(np.float32),
        "fc.bias": np.array([-logit_scale*borderline], dtype=np.float32),
    }
