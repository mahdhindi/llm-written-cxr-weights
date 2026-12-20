# weights_diag_v6.py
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
    b1[8:14] = -0.01
    w1[14, 0] = dog; b1[14] = -0.01     # ridge threshold halved in this pass
    w1[15, 0] = lap; b1[15] = -0.02
    w1[2, 0] = lap;  b1[2] = -0.005     # probe: low-threshold Laplacian (compare with filter 15)
    w1[5, 0] = dy;   b1[5] = -0.005     # fixed reference: low-threshold horizontal edge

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

    def haze(k, strict):                # grey and smooth
        mwide(k, 1.0, ctr)
        for j in E6: nb(k, j, -strict)

    def bright_smooth(k, strict):       # bright (ramp 0.60 -> 0.75) and smooth
        ctr(k, 7, -1.0 / 0.15); b2[k] = 1.0
        for j in E6: nb(k, j, -strict)

    def black(k):
        ctr(k, 0, 50.0); b2[k] = -2.0

    # ---- main channels ----
    black(0)                                            # 0: exact black (padding)
    total_contrast(1)                                   # 1: total contrast (zero fc weight)
    bright_smooth(4, 8.0)                               # 4: bright and smooth (new main channel)
    for j in (8, 9): ctr(9, j, 4.0)                     # 9: horizontal edge energy
    for j in (12, 13): ctr(10, j, 4.0)                  # 10: diagonal edge energy
    for j in (10, 11): ctr(11, j, 4.0)                  # 11: vertical edge energy
    ctr(13, 14, 6.0)                                    # 13: ridge
    ctr(14, 15, 10.0)                                   # 14: fine sharpness
    for j in E4: nb(15, j, 8.0)                         # 15: rib edges in dark band
    dwide(15, 3.0, ctr); b2[15] = -3.0
    haze(17, 4.0)                                       # 17: loose haze (penalty 8 -> 4)
    for j in E4: nb(18, j, 8.0)                         # 18: rib edges in grey band
    mwide(18, 3.0, ctr); b2[18] = -3.0
    haze(22, 8.0)                                       # 22: strict haze (penalty 16 -> 8)
    # 24..27: coarse steps on the darkness ramp 7
    w2[24, 7, 0, :] += 4.0 / 3.0; w2[24, 7, 2, :] -= 4.0 / 3.0; b2[24] = -0.6
    w2[25, 7, 0, :] -= 4.0 / 3.0; w2[25, 7, 2, :] += 4.0 / 3.0; b2[25] = -0.6
    w2[26, 7, :, 0] += 4.0 / 3.0; w2[26, 7, :, 2] -= 4.0 / 3.0; b2[26] = -0.6
    w2[27, 7, :, 0] -= 4.0 / 3.0; w2[27, 7, :, 2] += 4.0 / 3.0; b2[27] = -0.6
    for j in (10, 11): ctr(28, j, 4.0)                  # 28: crisp vertical edges
    b2[28] = -0.6
    w2[29, 7, :, :] += -1.0; w2[29, 7, 1, 1] += 9.0; b2[29] = -0.2   # 29: dark blob

    # ---- probes ----
    TCC = [2, 3, 5, 6, 7, 8]            # total contrast in cells (1,1) (1,2) (2,1) (2,2) (2,0) (2,3)
    for k in TCC: total_contrast(k)
    HZC = [12, 16, 19, 20]              # strict haze in cells (1,1) (1,2) (2,1) (2,2)
    for k in HZC: haze(k, 8.0)
    bright_smooth(21, 8.0)              # bright-smooth, row 1 central
    bright_smooth(23, 8.0)              # bright-smooth, row 2 central
    haze(30, 4.0)                       # loose haze, central 2x2
    haze(31, 4.0)                       # loose haze, lateral rows 1-2

    # ---------------- fc ----------------
    LUNG = np.array([[0.2, 0.5, 0.5, 0.2],
                     [0.7, 1.0, 1.0, 0.7],
                     [0.7, 1.0, 0.8, 0.7],
                     [0.1, 0.2, 0.2, 0.1]])
    LUNG12 = LUNG.copy(); LUNG12[0, :] = 0.0; LUNG12[3, :] = 0.0
    MIDC = LUNG12.copy(); MIDC[:, 0] = 0.0; MIDC[:, 3] = 0.0
    CEN = np.array([[0.0, 0.4, 0.4, 0.0],
                    [0.2, 1.0, 1.0, 0.2],
                    [0.6, 1.0, 1.0, 0.6],
                    [0.0, 0.0, 0.0, 0.0]])
    HZM = np.array([[0.0, 0.0, 0.0, 0.0],
                    [0.25, 1.0, 1.0, 0.25],
                    [1.0, 1.0, 1.0, 1.0],
                    [0.0, 0.0, 0.0, 0.0]])
    INNER = np.zeros((4, 4)); INNER[1:3, 1:3] = 1.0
    ROWS03 = np.zeros((4, 4)); ROWS03[0, :] = 1.0; ROWS03[3, :] = 1.0
    ROW1 = np.zeros((4, 4)); ROW1[1, :] = 1.0
    ROW2 = np.zeros((4, 4)); ROW2[2, :] = 1.0
    LAT12 = np.zeros((4, 4)); LAT12[1:3, 0] = 1.0; LAT12[1:3, 3] = 1.0

    def cell(r, c):
        m = np.zeros((4, 4)); m[r, c] = 1.0
        return m

    def cen_row(r):
        m = np.zeros((4, 4)); m[r, 1] = 1.0; m[r, 2] = 1.0
        return m

    PROBE = 0.05

    fcw = np.zeros((32, 4, 4), dtype=np.float64)
    fcw[0] = 0.4 * ROWS03        # black bars (shortcut, small)
    fcw[9] = -2.0 * CEN
    fcw[10] = -2.0 * CEN
    fcw[18] = -1.0 * CEN
    fcw[15] = -0.5 * LUNG
    fcw[17] = 1.5 * LUNG         # loose haze
    fcw[22] = 4.0 * HZM          # strict haze
    fcw[4] = 2.0 * INNER         # bright and smooth mediastinum (new)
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
    tc_cells = [(1, 1), (1, 2), (2, 1), (2, 2), (2, 0), (2, 3)]
    for k, (r, c) in zip(TCC, tc_cells): fcw[k] = -PROBE * cell(r, c)
    hz_cells = [(1, 1), (1, 2), (2, 1), (2, 2)]
    for k, (r, c) in zip(HZC, hz_cells): fcw[k] = PROBE * cell(r, c)
    fcw[21] = PROBE * cen_row(1)
    fcw[23] = PROBE * cen_row(2)
    fcw[30] = PROBE * INNER
    fcw[31] = PROBE * LAT12
    # channel 1: zero weight

    S = 0.3
    RAW_BIAS = 24.0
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
