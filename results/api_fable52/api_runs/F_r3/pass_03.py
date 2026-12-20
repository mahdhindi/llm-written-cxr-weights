# weights_diag_v3.py
import numpy as np
import math

def make_weights():
    # ---------------- conv1 (unchanged) ----------------
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float64)
    c1b = np.zeros(16, dtype=np.float64)
    box = np.ones((5, 5)) / 25.0

    c1w[0, 0] = box                                  # 0 mean brightness m
    c1w[1, 0] = -5.0 * box; c1b[1] = 0.30            # 1 pure black (bars)
    c1w[2, 0] = -box;       c1b[2] = 0.40            # 2 dark excess relu(0.40-m)
    c1w[3, 0] = box;        c1b[3] = -0.60           # 3 bright excess relu(m-0.60)

    he = np.zeros((5, 5)); he[0:2, :] = 0.1; he[3:5, :] = -0.1
    c1w[4, 0] = he;  c1w[5, 0] = -he                 # 4/5 horizontal edge
    ve = he.T.copy()
    c1w[6, 0] = ve;  c1w[7, 0] = -ve                 # 6/7 vertical edge

    d1 = np.zeros((5, 5)); d2 = np.zeros((5, 5))
    for i in range(5):
        for j in range(5):
            if i + j < 4: d1[i, j] = 0.1
            elif i + j > 4: d1[i, j] = -0.1
            if j > i: d2[i, j] = 0.1
            elif j < i: d2[i, j] = -0.1
    c1w[8, 0] = d1;  c1w[9, 0] = -d1                 # 8/9 diagonal edge
    c1w[10, 0] = d2; c1w[11, 0] = -d2                # 10/11 other diagonal edge

    on = -np.ones((5, 5)) / 16.0
    on[1:4, 1:4] = 1.0 / 9.0
    c1w[12, 0] = on; c1w[13, 0] = -on                # 12/13 on-centre / off-centre

    lap = np.zeros((5, 5)); lap[1:4, 1:4] = -1.0 / 8.0; lap[2, 2] = 1.0
    c1w[14, 0] = 2.0 * lap; c1w[15, 0] = -2.0 * lap  # 14/15 fine Laplacian

    # ---------------- conv2 ----------------
    W = np.zeros((32, 16, 3, 3), dtype=np.float64)
    b = np.zeros(32, dtype=np.float64)
    MEAN, BLACK, D40, BR60 = 0, 1, 2, 3
    HEP, HEN, VEP, VEN = 4, 5, 6, 7
    ON, OFF, LP, LN = 12, 13, 14, 15
    EDGES = [4, 5, 6, 7, 8, 9, 10, 11]

    def uni(k, c, t): W[k, c, :, :] += t / 9.0
    def row(k, c, r, t): W[k, c, r, :] += t / 3.0
    def col(k, c, q, t): W[k, c, :, q] += t / 3.0

    # 0 relative (Weber) contrast
    for e in EDGES: uni(0, e, 3.0)
    uni(0, MEAN, -1.5); uni(0, BLACK, -30.0)
    # 1 smooth and not dark
    for e in EDGES: uni(1, e, -4.0)
    uni(1, D40, -6.0); uni(1, BLACK, -30.0); b[1] = 0.6
    # E-type: strong edges, all orientations. Six identical copies, one per region
    for k in (14, 5, 6, 23, 2, 26):
        for e in EDGES: uni(k, e, 2.0)
        uni(k, BLACK, -30.0); b[k] = -0.5
    # S-type: smooth non-black tissue. Four identical copies, one per region
    for k in (15, 3, 4, 31):
        for e in EDGES: uni(k, e, -4.0)
        uni(k, BLACK, -30.0); b[k] = 0.6
    # 7 haze: mid-grey and low edge energy
    uni(7, D40, -7.5); uni(7, BR60, -7.5); b[7] = 0.5
    for e in EDGES: uni(7, e, -0.75)
    # 8 coarse bright horizontal band (rib)
    row(8, MEAN, 1, 8.0); row(8, MEAN, 0, -4.0); row(8, MEAN, 2, -4.0)
    uni(8, BLACK, -30.0); b[8] = -0.1
    # 9 coarse dark horizontal band (interspace)
    row(9, MEAN, 1, -8.0); row(9, MEAN, 0, 4.0); row(9, MEAN, 2, 4.0)
    uni(9, BLACK, -30.0); b[9] = -0.1
    # 10-13 edge energy per orientation
    for k, (p, n) in zip([10, 11, 12, 13], [(4, 5), (6, 7), (8, 9), (10, 11)]):
        uni(k, p, 4.0); uni(k, n, 4.0); uni(k, BLACK, -30.0); b[k] = -0.16
    # 16/17 bright-line / dark-gap energy
    uni(16, ON, 5.0); uni(16, BLACK, -30.0); b[16] = -0.1
    uni(17, OFF, 5.0); uni(17, BLACK, -30.0); b[17] = -0.1
    # 18 fine detail
    uni(18, LP, 3.0); uni(18, LN, 3.0); uni(18, BLACK, -30.0); b[18] = -0.06
    # 19 edges in dark surround
    for e in EDGES: uni(19, e, 2.0)
    uni(19, MEAN, -3.0); uni(19, BLACK, -30.0); b[19] = 0.8
    # 20 diaphragm-type edge: dark above, bright below
    row(20, HEN, 1, 5.0); row(20, D40, 0, 2.5); row(20, BR60, 2, 2.5)
    uni(20, BLACK, -30.0); b[20] = -1.0
    # 21 dark-left / bright-right border
    col(21, VEN, 1, 5.0); col(21, D40, 0, 2.5); col(21, BR60, 2, 2.5)
    uni(21, BLACK, -30.0); b[21] = -1.0
    # 22 bright-left / dark-right border
    col(22, VEP, 1, 5.0); col(22, BR60, 0, 2.5); col(22, D40, 2, 2.5)
    uni(22, BLACK, -30.0); b[22] = -1.0
    # 24/25 strong horizontal / vertical edges
    uni(24, HEP, 4.0); uni(24, HEN, 4.0); uni(24, BLACK, -30.0); b[24] = -0.48
    uni(25, VEP, 4.0); uni(25, VEN, 4.0); uni(25, BLACK, -30.0); b[25] = -0.48
    # 27 dark and smooth (air outside body)
    uni(27, MEAN, -5.0); uni(27, BLACK, -20.0); b[27] = 2.25
    for e in EDGES: uni(27, e, -4.0)
    # 28 coarse step: bright left -> dark right
    col(28, MEAN, 0, 6.0); col(28, MEAN, 2, -6.0); uni(28, BLACK, -30.0); b[28] = -0.15
    # 29 coarse step: dark left -> bright right
    col(29, MEAN, 0, -6.0); col(29, MEAN, 2, 6.0); uni(29, BLACK, -30.0); b[29] = -0.15
    # 30 lenient smooth non-black tissue
    for e in EDGES: uni(30, e, -4.0)
    uni(30, BLACK, -30.0); b[30] = 1.0

    # ---------------- fc ----------------
    LUNG = np.array([[0.25, 0.5, 0.5, 0.25],
                     [0.75, 1.0, 1.0, 0.75],
                     [0.75, 1.0, 1.0, 0.75],
                     [0.0, 0.0, 0.0, 0.0]])
    LOWER = np.array([[0.0, 0.0, 0.0, 0.0],
                      [0.0, 0.0, 0.0, 0.0],
                      [1.0, 1.0, 1.0, 1.0],
                      [0.5, 0.5, 0.5, 0.5]])
    MID = np.array([[0.0, 0.0, 0.0, 0.0],
                    [1.0, 1.0, 1.0, 1.0],
                    [1.0, 1.0, 1.0, 1.0],
                    [0.0, 0.0, 0.0, 0.0]])

    def cells(entries):
        m = np.zeros((4, 4))
        for (r, c, v) in entries:
            m[r, c] = v
        return m

    R0 = cells([(0, 0, 0.25), (0, 1, 0.5), (0, 2, 0.5), (0, 3, 0.25)])   # apical row (LUNG values)
    R1M = cells([(1, 1, 1.0), (1, 2, 1.0)])                              # row 1 medial
    R1L = cells([(1, 0, 0.75), (1, 3, 0.75)])                            # row 1 lateral
    R2M = cells([(2, 1, 1.0), (2, 2, 1.0)])                              # row 2 medial
    R2L = cells([(2, 0, 0.75), (2, 3, 0.75)])                            # row 2 lateral
    R3 = cells([(3, 0, 1.0), (3, 1, 1.0), (3, 2, 1.0), (3, 3, 1.0)])     # bottom row (token weight)
    MEDIAL = R1M + R2M
    LATERAL = R1L + R2L

    plan = {
        0: (-1.0, LUNG),
        1: (1.0, LUNG),
        # E-type regional copies (together = old channel 14 with weight -2 x LUNG)
        14: (-2.0, R1M), 5: (-2.0, R1L), 6: (-2.0, R2M), 23: (-2.0, R2L),
        2: (-2.0, R0), 26: (-0.2, R3),
        # S-type regional copies (together = old channel 15 with weight +3 x LUNG)
        15: (3.0, MEDIAL), 3: (3.0, LATERAL), 4: (3.0, R0), 31: (0.2, R3),
        7: (1.0, LUNG),
        8: (-2.0, LUNG), 9: (-2.0, LUNG),          # coarse rib bands: doubled
        10: (-2.0, LUNG), 11: (-1.0, LUNG), 12: (-1.0, LUNG), 13: (-1.0, LUNG),
        16: (-1.0, LUNG), 17: (-2.0, LUNG), 18: (-1.0, LUNG),
        19: (-0.5, LUNG), 20: (-2.0, LOWER), 21: (-1.0, MID), 22: (-1.0, MID),
        24: (-2.0, LUNG), 25: (-1.0, LUNG),
        27: (0.5, LUNG),
        28: (-1.0, LUNG), 29: (-1.0, LUNG),        # coarse left-right steps: doubled
        30: (1.0, LUNG),
    }
    S = 0.5
    fcw = np.zeros((1, 512), dtype=np.float64)
    for k in range(32):
        s, m = plan[k]
        fcw[0, k * 16:(k + 1) * 16] = (S * s * m).reshape(-1)
    fcb = np.array([9.5], dtype=np.float64)

    return {
        "conv1.weight": c1w.astype(np.float32),
        "conv1.bias": c1b.astype(np.float32),
        "conv2.weight": W.astype(np.float32),
        "conv2.bias": b.astype(np.float32),
        "fc.weight": fcw.astype(np.float32),
        "fc.bias": fcb.astype(np.float32),
    }
