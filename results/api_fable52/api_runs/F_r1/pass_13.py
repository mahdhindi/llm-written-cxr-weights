# weights_diag_v13.py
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
    vridge = np.outer(np.full(5, 0.2), np.array([-0.5, 0.25, 0.5, 0.25, -0.5]))
    w1[8, 0] = dy;  w1[9, 0] = -dy
    w1[10, 0] = dx; w1[11, 0] = -dx
    w1[12, 0] = d1; w1[13, 0] = d2
    b1[8:14] = -0.01
    w1[14, 0] = dog; b1[14] = -0.01
    w1[15, 0] = lap; b1[15] = -0.02
    w1[2, 0] = vridge; b1[2] = -0.01    # probe: vertical ridge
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

    def contrast_excess(k, cap):        # relu(total contrast - cap)
        total_contrast(k); b2[k] = -cap

    def haze(k, strict):                # grey and smooth
        mwide(k, 1.0, ctr)
        for j in E6: nb(k, j, -strict)

    def bright_smooth(k, strict):       # bright (ramp 0.60 -> 0.75) and smooth
        ctr(k, 7, -1.0 / 0.15); b2[k] = 1.0
        for j in E6: nb(k, j, -strict)

    def nondark_smooth(k, strict):      # local mean above 0.38 (ramp 0.30 -> 0.38) and smooth
        b2[k] = 1.0
        ctr(k, 4, -1.0 / (T[4] - T[3])); ctr(k, 3, 1.0 / (T[4] - T[3]))
        for j in E6: nb(k, j, -strict)

    def above30_smooth(k, strict):      # local mean above 0.30 (ramp 0.14 -> 0.30) and smooth
        b2[k] = 1.0
        ctr(k, 3, -1.0 / (T[3] - T[1])); ctr(k, 1, 1.0 / (T[3] - T[1]))
        for j in E6: nb(k, j, -strict)

    def black(k):
        ctr(k, 0, 50.0); b2[k] = -2.0

    def rib_dark(k):                    # rib edges inside the dark band
        for j in E4: nb(k, j, 8.0)
        dwide(k, 3.0, ctr); b2[k] = -3.0

    def rib_grey(k):                    # rib edges inside the grey band
        for j in E4: nb(k, j, 8.0)
        mwide(k, 3.0, ctr); b2[k] = -3.0

    def step_down(k, b):                # dark above, bright below
        w2[k, 7, 0, :] += 4.0 / 3.0; w2[k, 7, 2, :] -= 4.0 / 3.0; b2[k] = b

    def step_up(k, b):                  # bright above, dark below
        w2[k, 7, 0, :] -= 4.0 / 3.0; w2[k, 7, 2, :] += 4.0 / 3.0; b2[k] = b

    def step_right(k, b):               # dark left, bright right
        w2[k, 7, :, 0] += 4.0 / 3.0; w2[k, 7, :, 2] -= 4.0 / 3.0; b2[k] = b

    def step_left(k, b):                # bright left, dark right
        w2[k, 7, :, 0] -= 4.0 / 3.0; w2[k, 7, :, 2] += 4.0 / 3.0; b2[k] = b

    def crisp_vertical(k, b):
        for j in (10, 11): ctr(k, j, 4.0)
        b2[k] = b

    # ---- main channels (as passes 10-12, except channels 15 and 17) ----
    black(0)                                            # 0: exact black (padding)
    total_contrast(1)                                   # 1: total contrast (zero fc weight)
    bright_smooth(4, 8.0)                               # 4: bright and smooth
    total_contrast(8)                                   # 8: per-film sharpness reference
    for j in (8, 9): ctr(9, j, 4.0)                     # 9: horizontal edge energy
    for j in (12, 13): ctr(10, j, 4.0)                  # 10: diagonal edge energy
    for j in (10, 11): ctr(11, j, 4.0)                  # 11: vertical edge energy
    ctr(13, 14, 6.0)                                    # 13: ridge
    ctr(14, 15, 10.0)                                   # 14: fine sharpness
    rib_dark(15)                                        # 15: rib edges in dark band (mask changed)
    nondark_smooth(17, 16.0)                            # 17: strict not-dark and smooth (replaces loose haze)
    rib_grey(18)                                        # 18: rib edges in grey band
    haze(22, 8.0)                                       # 22: strict haze
    step_down(24, -0.6); step_up(25, -0.6)              # 24, 25: diaphragm / apex steps
    step_right(26, -0.6); step_left(27, -0.6)           # 26, 27: heart-border steps
    crisp_vertical(28, -0.6)                            # 28: crisp vertical edges
    w2[29, 7, :, :] += -1.0; w2[29, 7, 1, 1] += 9.0; b2[29] = -0.2   # 29: dark blob

    # ---- probes ----
    contrast_excess(2, 1.5)             # contrast above 1.5, row 1 lateral
    contrast_excess(3, 2.5)             # contrast above 2.5, row 1 lateral
    contrast_excess(5, 1.5)             # contrast above 1.5, central 2x2
    ctr(6, 2, 6.0)                      # vertical-ridge energy, row 1 central
    ctr(7, 2, 6.0)                      # vertical-ridge energy, row 2 central
    rib_grey(12)                        # rib edges in grey band, row 0 central
    above30_smooth(16, 16.0)            # above-0.30 and smooth, central 2x2
    nondark_smooth(19, 16.0)            # strict not-dark and smooth, cell (2,1)
    nondark_smooth(20, 16.0)            # strict not-dark and smooth, cell (2,2)
    ctr(21, 2, 6.0)                     # vertical-ridge energy, row 2 lateral
    black(23)                           # exact black, row 1 lateral
    # channels 30, 31: unused in this pass (silent)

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
    NDM = np.array([[0.0, 0.0, 0.0, 0.0],      # mask for strict not-dark and smooth
                    [0.0, 1.0, 1.0, 0.0],
                    [1.0, 1.0, 1.0, 1.0],
                    [0.0, 0.0, 0.0, 0.0]])
    INNER = np.zeros((4, 4)); INNER[1:3, 1:3] = 1.0
    ROWS03 = np.zeros((4, 4)); ROWS03[0, :] = 1.0; ROWS03[3, :] = 1.0
    ROW1 = np.zeros((4, 4)); ROW1[1, :] = 1.0
    ROW2 = np.zeros((4, 4)); ROW2[2, :] = 1.0

    def lat_row(r):
        m = np.zeros((4, 4)); m[r, 0] = 1.0; m[r, 3] = 1.0
        return m

    def cen_row(r):
        m = np.zeros((4, 4)); m[r, 1] = 1.0; m[r, 2] = 1.0
        return m

    def cell(r, c):
        m = np.zeros((4, 4)); m[r, c] = 1.0
        return m

    PROBE = 0.05

    fcw = np.zeros((32, 4, 4), dtype=np.float64)
    # main logit: as passes 10-12 except channels 15 and 17
    fcw[0] = 0.4 * ROWS03        # black bars (shortcut, small)
    fcw[9] = -2.0 * CEN
    fcw[10] = -2.0 * CEN
    fcw[18] = -1.0 * CEN
    fcw[15] = -2.0 * cen_row(2)  # changed: was -0.5 * LUNG
    fcw[17] = 3.0 * NDM          # changed: strict not-dark and smooth, was loose haze 1.5 * LUNG
    fcw[22] = 4.0 * HZM          # strict haze
    fcw[4] = 2.0 * INNER         # bright and smooth mediastinum
    fcw[11] = -4.0 * MIDC
    fcw[13] = -6.0 * INNER
    fcw[14] = -4.0 * INNER
    fcw[24] = -4.0 * ROW2
    fcw[25] = -2.0 * ROW1
    fcw[26] = -6.0 * MIDC
    fcw[27] = -6.0 * MIDC
    fcw[28] = -10.0 * MIDC
    fcw[29] = -3.0 * INNER
    fcw[8] = 16.0 * lat_row(1)   # per-film sharpness reference
    # probes
    fcw[2] = PROBE * lat_row(1)
    fcw[3] = PROBE * lat_row(1)
    fcw[5] = -PROBE * INNER
    fcw[6] = -PROBE * cen_row(1)
    fcw[7] = -PROBE * cen_row(2)
    fcw[12] = -PROBE * cen_row(0)
    fcw[16] = PROBE * INNER
    fcw[19] = PROBE * cell(2, 1)
    fcw[20] = PROBE * cell(2, 2)
    fcw[21] = -PROBE * lat_row(2)
    fcw[23] = PROBE * lat_row(1)
    # channel 1: zero weight; channels 30, 31: unused

    S = 0.3
    RAW_BIAS = 4.0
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
