# weights_diag_v4.py
import numpy as np
import math

def make_weights():
    # ---------------- conv1 ----------------
    T = [0.06, 0.14, 0.22, 0.30, 0.38, 0.48, 0.60, 0.75]
    w1 = np.zeros((16, 1, 5, 5), dtype=np.float64)
    b1 = np.zeros(16, dtype=np.float64)
    box = np.full((5, 5), 1.0 / 25.0)
    for j in (0, 1, 3, 4, 6, 7):        # darkness ramps relu(T - local mean)
        w1[j, 0] = -box
        b1[j] = T[j]
    rowp = np.array([-1.0, -1.0, 0.0, 1.0, 1.0])
    colp = np.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 9.0
    dy = np.outer(rowp, colp) / 2.0
    dx = dy.T.copy()
    d1 = np.zeros((5, 5)); d2 = np.zeros((5, 5))
    for r in range(5):
        for c in range(5):
            d1[r, c] = np.sign((r - 2) + (c - 2)) / 10.0
            d2[r, c] = np.sign((r - 2) - (c - 2)) / 10.0
    dog = np.full((5, 5), -1.0 / 16.0); dog[1:4, 1:4] = 1.0 / 9.0
    lap = np.zeros((5, 5)); lap[1:4, 1:4] = -1.0 / 8.0; lap[2, 2] = 1.0
    w1[8, 0] = dy;  w1[9, 0] = -dy
    w1[10, 0] = dx; w1[11, 0] = -dx
    w1[12, 0] = d1; w1[13, 0] = d2
    w1[14, 0] = dog; w1[15, 0] = lap
    b1[8:16] = -0.02
    w1[2, 0] = -dog; b1[2] = -0.02      # dark valley
    w1[5, 0] = dy;   b1[5] = -0.005     # low-threshold horizontal edge

    # ---------------- conv2 ----------------
    w2 = np.zeros((32, 16, 3, 3), dtype=np.float64)
    b2 = np.zeros(32, dtype=np.float64)

    def ctr(k, j, v):
        w2[k, j, 1, 1] += v

    def nb(k, j, v):
        w2[k, j, :, :] += v / 9.0

    def trap(k, lo1, lo2, hi1, hi2, v, f):
        f(k, hi2, v / (T[hi2] - T[hi1])); f(k, hi1, -v / (T[hi2] - T[hi1]))
        f(k, lo2, -v / (T[lo2] - T[lo1])); f(k, lo1, v / (T[lo2] - T[lo1]))

    def dwide(k, v, f): trap(k, 0, 1, 3, 4, v, f)   # dark band 0.14..0.30
    def mwide(k, v, f): trap(k, 3, 4, 6, 7, v, f)   # grey band 0.38..0.60

    E4 = [8, 9, 12, 13]
    E6 = [8, 9, 10, 11, 12, 13]

    def total_contrast(k):
        for j in E6: ctr(k, j, 2.0)
        ctr(k, 14, 3.0); ctr(k, 15, 5.0)

    def strict_haze(k):                 # grey and very smooth
        mwide(k, 1.0, ctr)
        for j in E6: nb(k, j, -16.0)

    def black(k):                       # exact black (padding)
        ctr(k, 0, 50.0); b2[k] = -2.0

    def dark30(k):                      # darkness below 0.30, scaled to 0..0.9
        ctr(k, 3, 3.0)

    # ---- main channels ----
    black(0)                                            # 0: exact black
    total_contrast(1)                                   # 1: reference (zero fc weight)
    for j in (8, 9): ctr(9, j, 4.0)                     # 9: horizontal edge energy
    for j in (12, 13): ctr(10, j, 4.0)                  # 10: diagonal edge energy
    for j in (10, 11): ctr(11, j, 4.0)                  # 11: vertical edge energy
    ctr(13, 14, 6.0)                                    # 13: ridge
    ctr(14, 15, 10.0)                                   # 14: fine sharpness
    for j in E4: nb(15, j, 8.0)                         # 15: rib edges in dark band
    dwide(15, 3.0, ctr); b2[15] = -3.0
    mwide(17, 1.0, ctr)                                 # 17: haze = grey and smooth
    for j in E6: nb(17, j, -8.0)
    for j in E4: nb(18, j, 8.0)                         # 18: rib edges in grey band
    mwide(18, 3.0, ctr); b2[18] = -3.0
    strict_haze(22)                                     # 22: strict haze (promoted)
    # 24..27: coarse steps on the darkness ramp 7
    w2[24, 7, 0, :] += 4.0 / 3.0; w2[24, 7, 2, :] -= 4.0 / 3.0; b2[24] = -0.6
    w2[25, 7, 0, :] -= 4.0 / 3.0; w2[25, 7, 2, :] += 4.0 / 3.0; b2[25] = -0.6
    w2[26, 7, :, 0] += 4.0 / 3.0; w2[26, 7, :, 2] -= 4.0 / 3.0; b2[26] = -0.6
    w2[27, 7, :, 0] -= 4.0 / 3.0; w2[27, 7, :, 2] += 4.0 / 3.0; b2[27] = -0.6
    for j in (10, 11): ctr(28, j, 4.0)                  # 28: crisp vertical edges
    b2[28] = -0.6
    w2[29, 7, :, :] += -1.0; w2[29, 7, 1, 1] += 9.0; b2[29] = -0.2   # 29: dark blob

    # ---- probes ----
    DK = [2, 3, 4, 5, 6, 7, 8, 12]      # darkness map: row0 C, row0 L, row1 C, row1 L, row2 C, row2 L, row3 C, row3 L
    for k in DK: dark30(k)
    BK = [16, 19, 20]                   # exact-black map: row 0, row 3, lateral rows 1-2
    for k in BK: black(k)
    # 21: composite reference = 1 + total contrast - darkness(<0.30)   (always positive)
    total_contrast(21); ctr(21, 3, -3.0); b2[21] = 1.0
    # 23: composite reference = 1 + total contrast - near-black(<0.06) (always positive)
    total_contrast(23); ctr(23, 0, -16.0); b2[23] = 1.0
    strict_haze(30)                     # strict haze, row 0 central
    strict_haze(31)                     # strict haze, row 3 central

    # ---------------- fc ----------------
    LUNG = np.array([[0.2, 0.5, 0.5, 0.2],
                     [0.7, 1.0, 1.0, 0.7],
                     [0.7, 1.0, 0.8, 0.7],
                     [0.1, 0.2, 0.2, 0.1]])
    LUNG12 = LUNG.copy(); LUNG12[0, :] = 0.0; LUNG12[3, :] = 0.0
    MIDC = LUNG12.copy(); MIDC[:, 0] = 0.0; MIDC[:, 3] = 0.0
    # new mask for rib-edge channels: central emphasis, row-1 lateral nearly dropped
    CEN = np.array([[0.0, 0.4, 0.4, 0.0],
                    [0.2, 1.0, 1.0, 0.2],
                    [0.6, 1.0, 1.0, 0.6],
                    [0.0, 0.0, 0.0, 0.0]])
    INNER = np.zeros((4, 4)); INNER[1:3, 1:3] = 1.0
    ROWS12 = np.zeros((4, 4)); ROWS12[1:3, :] = 1.0
    ROWS03 = np.zeros((4, 4)); ROWS03[0, :] = 1.0; ROWS03[3, :] = 1.0
    ROW0 = np.zeros((4, 4)); ROW0[0, :] = 1.0
    ROW1 = np.zeros((4, 4)); ROW1[1, :] = 1.0
    ROW2 = np.zeros((4, 4)); ROW2[2, :] = 1.0
    ROW3 = np.zeros((4, 4)); ROW3[3, :] = 1.0
    LAT12 = np.zeros((4, 4)); LAT12[1:3, 0] = 1.0; LAT12[1:3, 3] = 1.0

    def region(r, central):
        m = np.zeros((4, 4))
        if central:
            m[r, 1] = 1.0; m[r, 2] = 1.0
        else:
            m[r, 0] = 1.0; m[r, 3] = 1.0
        return m

    PROBE = 0.1

    fcw = np.zeros((32, 4, 4), dtype=np.float64)
    fcw[0] = 0.4 * ROWS03        # black bars (shortcut, small)
    fcw[9] = -2.0 * CEN          # mask changed in this pass
    fcw[10] = -2.0 * CEN         # mask changed in this pass
    fcw[18] = -1.0 * CEN         # mask changed in this pass
    fcw[15] = -0.5 * LUNG
    fcw[17] = 1.5 * LUNG         # loose haze, halved
    fcw[22] = 4.0 * ROWS12       # strict haze, promoted
    # central detail / heart-border channels (as in pass 3)
    fcw[11] = -4.0 * MIDC
    fcw[13] = -6.0 * INNER
    fcw[14] = -4.0 * INNER
    fcw[24] = -4.0 * ROW2
    fcw[25] = -2.0 * ROW1
    fcw[26] = -6.0 * MIDC
    fcw[27] = -6.0 * MIDC
    fcw[28] = -10.0 * MIDC
    fcw[29] = -3.0 * INNER
    # probes
    regs8 = [(0, True), (0, False), (1, True), (1, False), (2, True), (2, False), (3, True), (3, False)]
    for k, (r, c) in zip(DK, regs8): fcw[k] = PROBE * region(r, c)
    fcw[16] = PROBE * ROW0
    fcw[19] = PROBE * ROW3
    fcw[20] = PROBE * LAT12
    fcw[30] = PROBE * region(0, True)
    fcw[31] = PROBE * region(3, True)
    # channels 1, 21, 23: zero weight (reference channels)

    S = 0.3
    RAW_BIAS = 18.0
    fc_w = (S * fcw).reshape(1, 512)
    fc_b = np.array([S * RAW_BIAS])

    return {
        "conv1.weight": w1.astype(np.float32),
        "conv1.bias": b1.astype(np.float32),
        "conv2.weight": w2.astype(np.float32),
        "conv2.bias": b2.astype(np.float32),
        "fc.weight": fc_w.astype(np.float32),
        "fc.bias": fc_b.astype(np.float32),
    }
