# weights_diag_v5.py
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
    b1[8:14] = -0.01                    # edge threshold halved in this pass
    w1[14, 0] = dog; b1[14] = -0.02
    w1[15, 0] = lap; b1[15] = -0.02
    w1[2, 0] = dog;  b1[2] = -0.005     # probe: low-threshold ridge (compare with filter 14)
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

    def haze(k, strict):                # grey and smooth; larger 'strict' = smoother required
        mwide(k, 1.0, ctr)
        for j in E6: nb(k, j, -strict)

    def black(k):                       # exact black (padding)
        ctr(k, 0, 50.0); b2[k] = -2.0

    def step_down(k):                   # dark above, bright below (diaphragm)
        w2[k, 7, 0, :] += 4.0 / 3.0; w2[k, 7, 2, :] -= 4.0 / 3.0; b2[k] = -0.6

    def step_up(k):                     # bright above, dark below (apex)
        w2[k, 7, 0, :] -= 4.0 / 3.0; w2[k, 7, 2, :] += 4.0 / 3.0; b2[k] = -0.6

    def step_right(k):                  # dark left, bright right
        w2[k, 7, :, 0] += 4.0 / 3.0; w2[k, 7, :, 2] -= 4.0 / 3.0; b2[k] = -0.6

    def step_left(k):                   # bright left, dark right
        w2[k, 7, :, 0] -= 4.0 / 3.0; w2[k, 7, :, 2] += 4.0 / 3.0; b2[k] = -0.6

    def crisp_vertical(k):
        for j in (10, 11): ctr(k, j, 4.0)
        b2[k] = -0.6

    def dark_blob(k):
        w2[k, 7, :, :] += -1.0; w2[k, 7, 1, 1] += 9.0; b2[k] = -0.2

    def bright(k):                      # ramp 0.60 -> 0.75, then 1
        ctr(k, 7, -1.0 / 0.15); b2[k] = 1.0

    # ---- main channels ----
    black(0)                                            # 0: exact black
    total_contrast(1)                                   # 1: total contrast (zero fc weight)
    for j in (8, 9): ctr(9, j, 4.0)                     # 9: horizontal edge energy
    for j in (12, 13): ctr(10, j, 4.0)                  # 10: diagonal edge energy
    for j in (10, 11): ctr(11, j, 4.0)                  # 11: vertical edge energy
    ctr(13, 14, 6.0)                                    # 13: ridge
    ctr(14, 15, 10.0)                                   # 14: fine sharpness
    for j in E4: nb(15, j, 8.0)                         # 15: rib edges in dark band
    dwide(15, 3.0, ctr); b2[15] = -3.0
    haze(17, 8.0)                                       # 17: loose haze
    for j in E4: nb(18, j, 8.0)                         # 18: rib edges in grey band
    mwide(18, 3.0, ctr); b2[18] = -3.0
    haze(22, 16.0)                                      # 22: strict haze
    step_down(24); step_up(25); step_right(26); step_left(27)
    crisp_vertical(28)
    dark_blob(29)

    # ---- probes ----
    bright(2)                           # bright, central 2x2
    bright(3)                           # bright, lateral rows 1-2
    bright(4)                           # bright and smooth, central 2x2
    for j in E6: nb(4, j, -8.0)
    crisp_vertical(5)                   # crisp vertical edges, lateral rows 1-2
    dark_blob(6)                        # dark blob, lateral rows 1-2
    step_down(7)                        # diaphragm step, row 3
    step_down(8)                        # diaphragm step, row 1
    step_up(12)                         # apex step, row 0
    step_up(16)                         # apex step, row 2
    step_right(19)                      # dark-left/bright-right, lateral rows 1-2
    step_left(20)                       # bright-left/dark-right, lateral rows 1-2
    ctr(21, 2, 6.0)                     # low-threshold ridge energy, central 2x2
    haze(23, 16.0)                      # haze strictness 16, central 2x2
    haze(30, 8.0)                       # haze strictness 8, central 2x2
    haze(31, 32.0)                      # haze strictness 32, central 2x2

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
    ROW0 = np.zeros((4, 4)); ROW0[0, :] = 1.0
    ROW1 = np.zeros((4, 4)); ROW1[1, :] = 1.0
    ROW2 = np.zeros((4, 4)); ROW2[2, :] = 1.0
    ROW3 = np.zeros((4, 4)); ROW3[3, :] = 1.0
    LAT12 = np.zeros((4, 4)); LAT12[1:3, 0] = 1.0; LAT12[1:3, 3] = 1.0

    PROBE = 0.05

    fcw = np.zeros((32, 4, 4), dtype=np.float64)
    fcw[0] = 0.4 * ROWS03        # black bars (shortcut, small)
    fcw[9] = -2.0 * CEN
    fcw[10] = -2.0 * CEN
    fcw[18] = -1.0 * CEN
    fcw[15] = -0.5 * LUNG
    fcw[17] = 1.5 * LUNG         # loose haze
    fcw[22] = 4.0 * HZM          # strict haze, mask refined in this pass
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
    fcw[2] = -PROBE * INNER
    fcw[3] = -PROBE * LAT12
    fcw[4] = -PROBE * INNER
    fcw[5] = -PROBE * LAT12
    fcw[6] = -PROBE * LAT12
    fcw[7] = -PROBE * ROW3
    fcw[8] = -PROBE * ROW1
    fcw[12] = -PROBE * ROW0
    fcw[16] = -PROBE * ROW2
    fcw[19] = -PROBE * LAT12
    fcw[20] = -PROBE * LAT12
    fcw[21] = -PROBE * INNER
    fcw[23] = PROBE * INNER
    fcw[30] = PROBE * INNER
    fcw[31] = PROBE * INNER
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
