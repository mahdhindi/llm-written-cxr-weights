# weights_diag_v2.py
import numpy as np
import math

def make_weights():
    # ---------------- conv1 ----------------
    # darkness ramps relu(T - local mean); slots 2 and 5 are reused for probe filters
    T = [0.06, 0.14, 0.22, 0.30, 0.38, 0.48, 0.60, 0.75]
    w1 = np.zeros((16, 1, 5, 5), dtype=np.float64)
    b1 = np.zeros(16, dtype=np.float64)
    box = np.full((5, 5), 1.0 / 25.0)
    for j in (0, 1, 3, 4, 6, 7):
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
    # probe filters
    w1[2, 0] = -dog; b1[2] = -0.02      # dark valley (mirror of ridge filter 14)
    w1[5, 0] = dy;   b1[5] = -0.005     # horizontal edge, low threshold (compare with filter 8)

    # ---------------- conv2 ----------------
    w2 = np.zeros((32, 16, 3, 3), dtype=np.float64)
    b2 = np.zeros(32, dtype=np.float64)

    def ctr(k, j, v):
        w2[k, j, 1, 1] += v

    def nb(k, j, v):
        w2[k, j, :, :] += v / 9.0

    def tent(k, ja, jb, jc):
        a, b, c = T[ja], T[jb], T[jc]
        ctr(k, jc, 1.0 / (c - b))
        ctr(k, jb, -(1.0 / (c - b) + 1.0 / (b - a)))
        ctr(k, ja, 1.0 / (b - a))

    def trap(k, lo1, lo2, hi1, hi2, v, f):
        f(k, hi2, v / (T[hi2] - T[hi1])); f(k, hi1, -v / (T[hi2] - T[hi1]))
        f(k, lo2, -v / (T[lo2] - T[lo1])); f(k, lo1, v / (T[lo2] - T[lo1]))

    def dwide(k, v, f): trap(k, 0, 1, 3, 4, v, f)   # dark band 0.14..0.30
    def mwide(k, v, f): trap(k, 3, 4, 6, 7, v, f)   # grey band 0.38..0.60

    E4 = [8, 9, 12, 13]
    E6 = [8, 9, 10, 11, 12, 13]

    # 0: exact black (padding)
    ctr(0, 0, 50.0); b2[0] = -2.0
    # 1 (probe): total contrast = all edges + ridge + fine
    for j in E6: ctr(1, j, 2.0)
    ctr(1, 14, 3.0); ctr(1, 15, 5.0)
    # 2 (probe): valley energy
    ctr(2, 2, 6.0)
    # 3 (probe): dark-lung bin 0.14 / 0.30 / 0.38
    tent(3, 1, 3, 4)
    # 4 (probe): bin 0.30 / 0.38 / 0.60
    tent(4, 3, 4, 6)
    # 5 (probe): strict haze = grey and very smooth
    mwide(5, 1.0, ctr)
    for j in E6: nb(5, j, -16.0)
    # 6 (probe): wide-band haze (0.30..0.60 flat, soft 0.14..0.75) and smooth
    trap(6, 1, 3, 6, 7, 1.0, ctr)
    for j in E6: nb(6, j, -8.0)
    # 7 (probe): any smooth non-black content
    b2[7] = 1.0; ctr(7, 0, -50.0)
    for j in E6: nb(7, j, -8.0)
    # 8: bright
    ctr(8, 7, -1.0 / 0.15); b2[8] = 1.0
    # 9..11: edge energies
    for j in (8, 9): ctr(9, j, 4.0)
    for j in (12, 13): ctr(10, j, 4.0)
    for j in (10, 11): ctr(11, j, 4.0)
    # 12 (probe): rib edges inside bright (bone / mediastinum) areas only
    for j in E4: nb(12, j, 8.0)
    ctr(12, 7, -20.0)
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
    # 20 (probe): ridge + fine detail inside grey band
    nb(20, 14, 12.0); nb(20, 15, 20.0); mwide(20, 3.0, ctr); b2[20] = -3.0
    # 21 (probe): vertical edges inside grey band
    nb(21, 10, 8.0); nb(21, 11, 8.0); mwide(21, 3.0, ctr); b2[21] = -3.0
    # 22 (probe): crisp horizontal edges, 23 (probe): crisp diagonal edges
    for j in (8, 9): ctr(22, j, 4.0)
    b2[22] = -0.6
    for j in (12, 13): ctr(23, j, 4.0)
    b2[23] = -0.6
    # 24..27: coarse steps on the darkness ramp 7
    w2[24, 7, 0, :] += 4.0 / 3.0; w2[24, 7, 2, :] -= 4.0 / 3.0; b2[24] = -0.6
    w2[25, 7, 0, :] -= 4.0 / 3.0; w2[25, 7, 2, :] += 4.0 / 3.0; b2[25] = -0.6
    w2[26, 7, :, 0] += 4.0 / 3.0; w2[26, 7, :, 2] -= 4.0 / 3.0; b2[26] = -0.6
    w2[27, 7, :, 0] -= 4.0 / 3.0; w2[27, 7, :, 2] += 4.0 / 3.0; b2[27] = -0.6
    # 28: crisp vertical edges
    for j in (10, 11): ctr(28, j, 4.0)
    b2[28] = -0.6
    # 29: dark blob vs its 8 neighbours
    w2[29, 7, :, :] += -1.0; w2[29, 7, 1, 1] += 9.0; b2[29] = -0.2
    # 30 (probe): bright blob vs its 8 neighbours
    w2[30, 7, :, :] += 1.0; w2[30, 7, 1, 1] += -9.0; b2[30] = -0.2
    # 31 (probe): low-threshold horizontal edge energy
    ctr(31, 5, 8.0)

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
    PROBE = 0.1                   # tiny weight: reports lung-cell contribution only

    fcw = np.zeros((32, 4, 4), dtype=np.float64)
    fcw[0] = 0.4 * ROWS03        # black bars (shortcut, small)
    # main normal evidence: local contrast in the lung cells
    fcw[9] = -2.0 * LUNG12
    fcw[10] = -2.0 * LUNG12
    fcw[11] = -2.0 * MIDC
    fcw[13] = -3.0 * INNER
    fcw[14] = -2.0 * INNER
    fcw[15] = -0.5 * LUNG
    fcw[18] = -1.0 * LUNG12      # sign flipped after pass 1
    # heart / diaphragm border crispness
    fcw[24] = -2.0 * ROW2
    fcw[25] = -1.0 * ROW1
    fcw[26] = -3.0 * MIDC
    fcw[27] = -3.0 * MIDC
    fcw[28] = -5.0 * MIDC
    fcw[29] = -1.5 * INNER
    # pneumonia evidence
    fcw[17] = 3.0 * LUNG         # haze
    # probes
    fcw[2] = -PROBE * INNER
    fcw[3] = -PROBE * LUNG
    fcw[4] = -PROBE * LUNG
    fcw[5] = PROBE * LUNG
    fcw[6] = PROBE * LUNG
    fcw[7] = PROBE * LUNG
    fcw[12] = -PROBE * LUNG12
    fcw[20] = -PROBE * LUNG12
    fcw[21] = -PROBE * MIDC
    fcw[22] = -PROBE * LUNG12
    fcw[23] = -PROBE * LUNG12
    fcw[30] = -PROBE * INNER
    fcw[31] = -PROBE * LUNG12
    # channels 1, 8, 16, 19: zero weight, separation read-out only

    S = 0.3
    RAW_BIAS = 14.0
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
