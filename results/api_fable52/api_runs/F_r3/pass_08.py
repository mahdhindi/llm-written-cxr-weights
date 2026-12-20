# weights_diag_v8.py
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
    # 2 REFERENCE: low-threshold edge energy, all orientations (read in row 3)
    for e in EDGES: uni(2, e, 1.0)
    uni(2, BLACK, -30.0); b[2] = -0.05
    # 6 REFERENCE: visible-area indicator (read in row 3)
    uni(6, BLACK, -1.667); b[6] = 0.5
    # 4 strict smooth non-black tissue
    for e in EDGES: uni(4, e, -4.0)
    uni(4, BLACK, -30.0); b[4] = 0.4
    # 3, 5, 7 unused
    # 8 coarse bright horizontal band (rib)
    row(8, MEAN, 1, 8.0); row(8, MEAN, 0, -4.0); row(8, MEAN, 2, -4.0)
    uni(8, BLACK, -30.0); b[8] = -0.1
    # 9 coarse dark horizontal band (interspace)
    row(9, MEAN, 1, -8.0); row(9, MEAN, 0, 4.0); row(9, MEAN, 2, 4.0)
    uni(9, BLACK, -30.0); b[9] = -0.1
    # 10-13 edge energy per orientation
    for k, (p, n) in zip([10, 11, 12, 13], [(4, 5), (6, 7), (8, 9), (10, 11)]):
        uni(k, p, 4.0); uni(k, n, 4.0); uni(k, BLACK, -30.0); b[k] = -0.16
    # 14/19/23 strong edges, all orientations (medial / row-1 lateral / row-2 lateral copies)
    for k in (14, 19, 23):
        for e in EDGES: uni(k, e, 2.0)
        uni(k, BLACK, -30.0); b[k] = -0.5
    # 15/21/31 smooth non-black tissue (medial / row-1 lateral / row-2 lateral copies)
    # 25 MEASURE: identical copy read in row 3
    for k in (15, 21, 31, 25):
        for e in EDGES: uni(k, e, -4.0)
        uni(k, BLACK, -30.0); b[k] = 0.6
    # 16/17 bright-line / dark-gap energy
    uni(16, ON, 5.0); uni(16, BLACK, -30.0); b[16] = -0.1
    uni(17, OFF, 5.0); uni(17, BLACK, -30.0); b[17] = -0.1
    # 18 fine detail
    uni(18, LP, 3.0); uni(18, LN, 3.0); uni(18, BLACK, -30.0); b[18] = -0.06
    # 20 diaphragm-type edge: dark above, bright below
    row(20, HEN, 1, 5.0); row(20, D40, 0, 2.5); row(20, BR60, 2, 2.5)
    uni(20, BLACK, -30.0); b[20] = -1.0
    # 22 bright-left / dark-right border
    col(22, VEP, 1, 5.0); col(22, BR60, 0, 2.5); col(22, D40, 2, 2.5)
    uni(22, BLACK, -30.0); b[22] = -1.0
    # 26, 27 unused
    # 28 coarse step: bright left -> dark right
    col(28, MEAN, 0, 6.0); col(28, MEAN, 2, -6.0); uni(28, BLACK, -30.0); b[28] = -0.15
    # 29 coarse step: dark left -> bright right
    col(29, MEAN, 0, -6.0); col(29, MEAN, 2, 6.0); uni(29, BLACK, -30.0); b[29] = -0.15
    # 30 lenient smooth non-black tissue (lung mask)
    # 24 MEASURE: identical copy read in row 3
    for k in (30, 24):
        for e in EDGES: uni(k, e, -4.0)
        uni(k, BLACK, -30.0); b[k] = 1.0

    # ---------------- fc ----------------
    LUNG_E = np.array([[0.0, 0.0, 0.0, 0.0],
                       [0.5, 1.0, 1.0, 0.5],
                       [0.75, 1.0, 1.0, 0.75],
                       [0.0, 0.0, 0.0, 0.0]])
    LUNG_S = np.array([[0.0, 0.0, 0.0, 0.0],
                       [0.5, 1.0, 1.0, 0.5],
                       [0.5, 1.0, 1.0, 0.5],
                       [0.0, 0.0, 0.0, 0.0]])
    MEDIAL = np.array([[0.0, 0.0, 0.0, 0.0],
                       [0.0, 1.0, 1.0, 0.0],
                       [0.0, 1.0, 1.0, 0.0],
                       [0.0, 0.0, 0.0, 0.0]])
    R1L = np.array([[0.0, 0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0, 1.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0]])
    R2L = np.array([[0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0, 1.0],
                    [0.0, 0.0, 0.0, 0.0]])
    MID = np.array([[0.0, 0.0, 0.0, 0.0],
                    [1.0, 1.0, 1.0, 1.0],
                    [1.0, 1.0, 1.0, 1.0],
                    [0.0, 0.0, 0.0, 0.0]])
    ROW2 = np.array([[0.0, 0.0, 0.0, 0.0],
                     [0.0, 0.0, 0.0, 0.0],
                     [1.0, 1.0, 1.0, 1.0],
                     [0.0, 0.0, 0.0, 0.0]])
    ROW3 = np.array([[0.0, 0.0, 0.0, 0.0],
                     [0.0, 0.0, 0.0, 0.0],
                     [0.0, 0.0, 0.0, 0.0],
                     [1.0, 1.0, 1.0, 1.0]])
    ZERO = np.zeros((4, 4))

    T = 0.1          # token weight for measurement channels
    REF = 8.0        # film-contrast reference strength, back to 8 (x S = 1.6 per row-3 cell)
    DENS = 0.4       # typical abdominal edge energy per unit of visible area
    plan = {
        0: (-1.0, LUNG_E),
        1: (2.0, LUNG_S),
        2: (REF, ROW3),                 # reference: abdominal edge energy
        6: (-REF * DENS, ROW3),         # reference: minus expected energy for the visible area
        3: (0.0, ZERO), 5: (0.0, ZERO), 7: (0.0, ZERO),
        4: (3.0, LUNG_S),
        8: (-2.0, LUNG_E), 9: (-2.0, LUNG_E),
        10: (-2.0, LUNG_E), 11: (-1.0, LUNG_E), 12: (-1.0, LUNG_E), 13: (-1.0, LUNG_E),
        # strong edges: medial 1.0, row-1 lateral 0.5, row-2 lateral 0.75 (same as before, split)
        14: (-2.0, MEDIAL), 19: (-2.0 * 0.5, R1L), 23: (-2.0 * 0.75, R2L),
        # smooth tissue: medial 1.0, lateral 0.5 (same as before, split by row)
        15: (6.0, MEDIAL), 21: (6.0 * 0.5, R1L), 31: (6.0 * 0.5, R2L),
        16: (-1.0, LUNG_E), 17: (-2.0, LUNG_E), 18: (-1.0, LUNG_E),
        20: (-2.0, ROW2),
        22: (-1.0, MID),
        24: (-T, ROW3),                 # measure: lenient smooth area in the abdomen row
        25: (-T, ROW3),                 # measure: standard smooth area in the abdomen row
        26: (0.0, ZERO), 27: (0.0, ZERO),
        28: (-1.0, LUNG_E), 29: (-1.0, LUNG_E),
        30: (2.0, LUNG_S),
    }
    S = 0.2
    fcw = np.zeros((1, 512), dtype=np.float64)
    for k in range(32):
        s, m = plan[k]
        fcw[0, k * 16:(k + 1) * 16] = (S * s * m).reshape(-1)
    fcb = np.array([2.5], dtype=np.float64)

    return {
        "conv1.weight": c1w.astype(np.float32),
        "conv1.bias": c1b.astype(np.float32),
        "conv2.weight": W.astype(np.float32),
        "conv2.bias": b.astype(np.float32),
        "fc.weight": fcw.astype(np.float32),
        "fc.bias": fcb.astype(np.float32),
    }
