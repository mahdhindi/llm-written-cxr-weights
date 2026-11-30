# weights_zeroshot.py
import numpy as np
import math


def make_weights():
    """Return the six deterministic WrittenCNN parameter arrays."""
    w1 = np.zeros((16, 1, 5, 5), dtype=np.float32)
    b1 = np.zeros(16, dtype=np.float32)
    w2 = np.zeros((32, 16, 3, 3), dtype=np.float32)
    b2 = np.zeros(32, dtype=np.float32)
    fc = np.zeros((32, 4, 4), dtype=np.float32)

    y, x = np.mgrid[-2:3, -2:3]
    rr = x*x + y*y

    def unit_sum(a):
        return a / a.sum()

    def balanced(a):
        a = a - a.mean()
        return a / np.maximum(a, 0.0).sum()

    def gauss(s):
        return unit_sum(np.exp(-rr / (2.0*s*s)))

    smooth = gauss(1.15)
    w1[0, 0] = smooth
    w1[1, 0] = -smooth
    b1[1] = 1.0

    for k in range(4):
        angle = k * math.pi / 4.0
        u = x*math.cos(angle) + y*math.sin(angle)
        v = -x*math.sin(angle) + y*math.cos(angle)
        along = np.exp(-0.5*(u/1.65)**2)
        bar = unit_sum(along * np.exp(-0.5*(v/0.62)**2))
        flank = unit_sum(along * (
            np.exp(-0.5*((v-1.65)/0.72)**2) +
            np.exp(-0.5*((v+1.65)/0.72)**2)
        ))
        ridge = balanced(bar - flank)
        w1[2+k, 0] = ridge
        w1[6+k, 0] = -ridge

    spot = balanced(gauss(0.78) - gauss(1.72))
    w1[10, 0] = spot
    w1[11, 0] = -spot
    dx = balanced(x * gauss(1.16))
    dy = balanced(y * gauss(1.16))
    for k, filt in enumerate((dx, -dx, dy, -dy)):
        w1[12+k, 0] = filt

    avg = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]],
                   dtype=np.float32) / 16.0

    for k, threshold in enumerate((0.55, 0.35, 0.095, 0.025)):
        w2[k, 0] = -0.30 * avg
        w2[k, 1] = 0.70 * avg
        b2[k] = threshold - 0.70

    for k, threshold in ((4, 0.40), (5, 0.66)):
        w2[k, 1] = -avg
        b2[k] = 1.0 - threshold

    for k, threshold in ((6, 0.67), (7, 0.87)):
        w2[k, 0] = avg
        b2[k] = -threshold

    surround = np.full((3, 3), -0.125, dtype=np.float32)
    surround[1, 1] = 1.0
    for k, sign in ((8, 1.0), (9, -1.0)):
        w2[k, 0] = 0.5 * sign * surround
        w2[k, 1] = -0.5 * sign * surround
        for j in (10, 11):
            w2[k, j] = -0.14 * avg
        for j in (12, 13, 14, 15):
            w2[k, j] = -0.075 * avg
        b2[k] = -0.009

    steps = ((0, 1), (1, 1), (1, 0), (1, -1))
    for group in range(2):
        start = 2 + 4*group
        for j, (di, dj) in enumerate(steps):
            if j == 2:
                continue  # Channels 12 and 16 now form the gated pair.
            k = 10 + 4*group + j
            line = np.zeros((3, 3), dtype=np.float32)
            line[1, 1] = 0.50
            line[1+di, 1+dj] = 0.25
            line[1-di, 1-dj] = 0.25
            w2[k, start+j] = line
            w2[k, start+(j+2) % 4] = -0.65 * line
            b2[k] = -0.012

    # Difference of two hinges approximates darkness limited by detail.
    for k in (12, 16):
        w2[k, 0] = -0.30 * avg
        w2[k, 1] = 0.70 * avg
        b2[k] = 0.56 - 0.70
    for j in range(2, 10):
        w2[16, j] = -(4.0 / 8.0) * avg

    for k, threshold in enumerate((0.36, 0.96, 0.08, 0.36), start=18):
        w2[k, 0] = 0.80 * avg
        w2[k, 1] = -0.20 * avg
        b2[k] = 0.20 - threshold

    right = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                     dtype=np.float32) / 4.0
    for j, strip in enumerate((right, -right, right.T, -right.T)):
        for t, threshold in enumerate((0.025, 0.185)):
            k = 22 + 2*j + t
            w2[k, 0] = 0.50 * strip
            w2[k, 1] = -0.50 * strip
            b2[k] = -threshold

    for k, threshold in ((30, 0.006), (31, 0.046)):
        for j, orientation_weight in ((0, 0.5), (1, 0.25), (3, 0.25)):
            w2[k, 2+j] = 0.5 * orientation_weight * avg
            w2[k, 6+j] = 0.5 * orientation_weight * avg
        b2[k] = -threshold

    lung = np.array([
        [0.00, 0.01, 0.01, 0.00],
        [0.04, 0.21, 0.21, 0.04],
        [0.05, 0.19, 0.17, 0.05],
        [0.00, 0.01, 0.01, 0.00],
    ], dtype=np.float32)
    reference = np.array([
        [0.025, 0.065, 0.065, 0.025],
        [0.035, 0.115, 0.115, 0.035],
        [0.035, 0.115, 0.115, 0.035],
        [0.030, 0.080, 0.080, 0.030],
    ], dtype=np.float32)

    fc[0] = (-5.8 / 0.20) * lung
    fc[1] = -fc[0]
    fc[2] = (5.8 / 0.070) * lung
    fc[3] = -fc[2]
    fc[4] = (4.8 / 0.26) * lung
    fc[5] = -fc[4]
    fc[6] = (-1.0 / 0.20) * reference
    fc[7] = -fc[6]
    fc[8] = 13.0 * lung
    fc[9] = 6.0 * lung
    for j, scale in ((0, 5.0), (1, 3.5), (3, 3.5)):
        fc[10+j] = -scale * lung
        fc[14+j] = -0.4 * scale * lung

    peripheral = np.array([
        [0.00, 0.11, 0.11, 0.00],
        [0.09, 0.05, 0.05, 0.09],
        [0.09, 0.05, 0.05, 0.09],
        [0.00, 0.11, 0.11, 0.00],
    ], dtype=np.float32)
    fc[12] = -20.0 * peripheral
    fc[16] = -fc[12]

    tissue_reference = np.array([
        [0.015, 0.155, 0.155, 0.015],
        [0.020, 0.035, 0.035, 0.020],
        [0.020, 0.035, 0.035, 0.020],
        [0.025, 0.195, 0.195, 0.025],
    ], dtype=np.float32)
    fc[18] = -12.0 * tissue_reference
    fc[19] = -fc[18]
    fc[20] = (12.0 * 0.30 / 0.28) * tissue_reference
    fc[21] = -fc[20]

    contour = np.zeros((4, 4, 4), dtype=np.float32)
    contour[0, 1:3, 1] = (0.09, 0.15)
    contour[1, 1:3, 2] = (0.09, 0.15)
    contour[2, 2, 1:3] = (0.17, 0.13)
    contour[2, 3, 1:3] = (0.060, 0.040)
    contour[3, 0, 1:3] = (0.020, 0.020)
    contour[3, 1, 1:3] = (0.040, 0.040)
    for j in range(4):
        k = 22 + 2*j
        fc[k] = (-8.0 / 0.160) * contour[j]
        fc[k+1] = -fc[k]

    for k, col in ((22, 3), (24, 0)):
        fc[k, 1:3, col] -= 5.0 * 0.25 / 0.160
        fc[k+1, 1:3, col] += 5.0 * 0.25 / 0.160

    ends = np.zeros((4, 4), dtype=np.float32)
    ends[0, 1:3] = (0.30, 0.30)
    ends[3, 1:3] = (0.20, 0.20)
    center = np.zeros((4, 4), dtype=np.float32)
    center[1:3, 1:3] = 0.25
    fc[30] = (3.0 * center - 9.0 * ends) / 0.040
    fc[31] = -fc[30]

    bias = 0.35 + 5.8*0.42 - 4.8*0.45 + 1.0*0.35 - 1.0
    bias += 8.0 * 0.18
    bias += 9.0 * 0.30
    bias += 5.0 * 0.20
    bias += 20.0 * 0.05
    return {
        "conv1.weight": w1,
        "conv1.bias": b1,
        "conv2.weight": w2,
        "conv2.bias": b2,
        "fc.weight": fc.reshape(1, 512),
        "fc.bias": np.array([bias], dtype=np.float32),
    }
