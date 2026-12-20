# weights_diag_v1.py
import numpy as np
import math

def make_weights():
    # ---------------- conv1 ----------------
    T = [0.06, 0.14, 0.22, 0.30, 0.38, 0.48, 0.60, 0.75]   # darkness-ramp knots
    w1 = np.zeros((16, 1, 5, 5), dtype=np.float64)
    b1 = np.zeros(16, dtype=np.float64)
    box = np.full((5, 5), 1.0 / 25.0)
    for j in range(8):                 # relu(T[j] - local mean)
        w1[j, 0] = -box
        b1[j] = T[j]
    rowp = np.array([-1.0, -1.0, 0.0, 1.0, 1.0])
    colp = np.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 9.0
    dy = np.outer(rowp, colp) / 2.0    # unit step (bright below) -> response = step height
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

    # ---------------- conv2 ----------------
    w2 = np.zeros((32, 16, 3, 3), dtype=np.float64)
    b2 = np.zeros(32, dtype=np.float64)

    def ctr(k, j, v):
        w2[k, j, 1, 1] += v

    def nb(k, j, v):                   # 3x3 mean
        w2[k, j, :, :] += v / 9.0

    def tent(k, ja, jb, jc):           # bin peaking at T[jb], zero at T[ja] and T[jc]
        a, b, c = T[ja], T[jb], T[jc]
        ctr(k, jc, 1.0 / (c - b))
        ctr(k, jb, -(1.0 / (c - b) + 1.0 / (b - a)))
        ctr(k, ja, 1.0 / (b - a))

    def trap(k, lo1, lo2, hi1, hi2, v, f):   # rises T[lo1]->T[lo2], flat, falls T[hi1]->T[hi2]
        f(k, hi2, v / (T[hi2] - T[hi1])); f(k, hi1, -v / (T[hi2] - T[hi1]))
        f(k, lo2, -v / (T[lo2] - T[lo1])); f(k, lo1, v / (T[lo2] - T[lo1]))

    def dwide(k, v, f): trap(k, 0, 1, 3, 4, v, f)   # dark band 0.14..0.30 (soft 0.06..0.38)
    def mwide(k, v, f): trap(k, 3, 4, 6, 7, v, f)   # grey band 0.38..0.60 (soft 0.30..0.75)

    E4 = [8, 9, 12, 13]                # rib-like edges (horizontal + diagonal)
    E6 = [8, 9, 10, 11, 12, 13]        # all edges

    # 0: exact black (padding)
    ctr(0, 0, 50.0); b2[0] = -2.0
    # 1: near-black bin, tent(0, .06, .14)
    ctr(1, 1, 1.0 / 0.08); ctr(1, 0, -(1.0 / 0.08 + 1.0 / 0.06))
    # 2..7: histogram bins
    tent(2, 0, 1, 2); tent(3, 1, 2, 3); tent(4, 2, 3, 4)
    tent(5, 3, 4, 5); tent(6, 4, 5, 6); tent(7, 5, 6, 7)
    # 8: bright (ramp 0.60 -> 0.75, then 1)
    ctr(8, 7, -1.0 / 0.15); b2[8] = 1.0
    # 9..11: edge energies
    for j in (8, 9): ctr(9, j, 4.0)
    for j in (12, 13): ctr(10, j, 4.0)
    for j in (10, 11): ctr(11, j, 4.0)
    # 12: crisp rib edges only
    for j in E4: ctr(12, j, 4.0)
    b2[12] = -1.0
    # 13: ridge, 14: fine sharpness
    ctr(13, 14, 6.0)
    ctr(14, 15, 10.0)
    # 15: rib edges inside dark band
    for j in E4: nb(15, j, 8.0)
    dwide(15, 3.0, ctr); b2[15] = -3.0
    # 16: dark and smooth
    dwide(16, 1.0, ctr)
    for j in E6: nb(16, j, -8.0)
    # 17: haze = grey and smooth
    mwide(17, 1.0, ctr)
    for j in E6: nb(17, j, -8.0)
    # 18: rib edges inside grey band
    for j in E4: nb(18, j, 8.0)
    mwide(18, 3.0, ctr); b2[18] = -3.0
    # 19: bright and smooth
    ctr(19, 7, -1.0 / 0.15); b2[19] = 1.0
    for j in E6: nb(19, j, -8.0)
    # 20: ridge inside dark band, 21: fine detail inside dark band
    nb(20, 14, 12.0); dwide(20, 3.0, ctr); b2[20] = -3.0
    nb(21, 15, 20.0); dwide(21, 3.0, ctr); b2[21] = -3.0
    # 22: solid dark core
    dwide(22, 2.0, nb); b2[22] = -1.0
    # 23: narrower dark band (0.14..0.22, soft 0.06..0.30)
    trap(23, 0, 1, 2, 3, 1.0, ctr)
    # 24..27: coarse steps on the linear darkness channel 7
    w2[24, 7, 0, :] += 4.0 / 3.0; w2[24, 7, 2, :] -= 4.0 / 3.0; b2[24] = -0.6   # dark above, bright below
    w2[25, 7, 0, :] -= 4.0 / 3.0; w2[25, 7, 2, :] += 4.0 / 3.0; b2[25] = -0.6   # bright above, dark below
    w2[26, 7, :, 0] += 4.0 / 3.0; w2[26, 7, :, 2] -= 4.0 / 3.0; b2[26] = -0.6   # dark left, bright right
    w2[27, 7, :, 0] -= 4.0 / 3.0; w2[27, 7, :, 2] += 4.0 / 3.0; b2[27] = -0.6   # bright left, dark right
    # 28: crisp vertical edges
    for j in (10, 11): ctr(28, j, 4.0)
    b2[28] = -0.6
    # 29: dark blob vs its 8 neighbours
    w2[29, 7, :, :] += -1.0; w2[29, 7, 1, 1] += 9.0; b2[29] = -0.2
    # 30: grey core
    mwide(30, 2.0, nb); b2[30] = -1.0
    # 31: wider dark band (flat 0.14..0.38, soft to 0.48)
    trap(31, 0, 1, 4, 5, 1.0, ctr)

    # ---------------- fc ----------------
    LUNG = np.array([[0.2, 0.5, 0.5, 0.2],
                     [0.7, 1.0, 1.0, 0.7],
                     [0.7, 1.0, 0.8, 0.7],
                     [0.1, 0.2, 0.2, 0.1]])
    LUNG12 = LUNG.copy(); LUNG12[0, :] = 0.0; LUNG12[3, :] = 0.0
    MIDC = LUNG12.copy(); MIDC[:, 0] = 0.0; MIDC[:, 3] = 0.0
    INNER = np.zeros((4, 4)); INNER[1:3, 1:3] = 1.0
    ROWS03 = np.zeros((4, 4)); ROWS03[0, :] = 1.0; ROWS03[3, :] = 1.0
    ROW1 = np.zeros((4, 4)); ROW1[1, :] = 1.0
    ROW2 = np.zeros((4, 4)); ROW2[2, :] = 1.0

    fcw = np.zeros((32, 4, 4), dtype=np.float64)
    fcw[0] = 0.5 * ROWS03        # black bars (shortcut, small)
    fcw[2] = -3.0 * LUNG         # dark bins -> normal
    fcw[3] = -4.0 * LUNG
    fcw[4] = -3.0 * LUNG
    fcw[5] = -1.0 * LUNG
    fcw[6] = 2.0 * LUNG          # grey bins in lung cells -> pneumonia
    fcw[7] = 2.0 * LUNG
    fcw[9] = -1.0 * LUNG12       # rib edges -> normal
    fcw[10] = -1.0 * LUNG12
    fcw[11] = -0.5 * MIDC
    fcw[12] = -1.5 * LUNG12
    fcw[13] = -1.0 * INNER
    fcw[14] = -1.0 * INNER
    fcw[15] = -1.5 * LUNG        # ribbed dark lung -> normal
    fcw[17] = 1.5 * LUNG         # haze -> pneumonia
    fcw[18] = 0.5 * LUNG12
    fcw[20] = -1.0 * LUNG
    fcw[21] = -1.0 * LUNG
    fcw[22] = -2.0 * LUNG
    fcw[23] = -1.0 * LUNG
    fcw[24] = -1.0 * ROW2        # sharp diaphragm / lung base
    fcw[25] = -0.5 * ROW1
    fcw[26] = -0.5 * MIDC
    fcw[27] = -0.5 * MIDC
    fcw[28] = -1.0 * MIDC
    fcw[29] = -0.5 * INNER
    fcw[30] = 1.0 * LUNG
    # channels 1, 8, 16, 19, 31: zero weight, diagnostic only in this pass

    S = 0.3                      # global scale to avoid saturated probabilities
    RAW_BIAS = 15.0              # cancels the estimated borderline-film sum (about -15)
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
