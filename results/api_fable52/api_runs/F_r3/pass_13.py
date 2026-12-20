# weights_diag_v13.py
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
    # 4 strict smooth non-black tissue
    for e in EDGES: uni(4, e, -4.0)
    uni(4, BLACK, -30.0); b[4] = 0.4
    # 8 coarse bright horizontal band (rib)
    row(8, MEAN, 1, 8.0); row(8, MEAN, 0, -4.0); row(8, MEAN, 2, -4.0)
    uni(8, BLACK, -30.0); b[8] = -0.1
    # 9 coarse dark horizontal band (interspace)
    row(9, MEAN, 1, -8.0); row(9, MEAN, 0, 4.0); row(9, MEAN, 2, 4.0)
    uni(9, BLACK, -30.0); b[9] = -0.1
    # 10-13 edge energy per orientation
    for k, (p, n) in zip([10, 11, 12, 13], [(4, 5), (6, 7), (8, 9), (10, 11)]):
        uni(k, p, 4.0); uni(k, n, 4.0); uni(k, BLACK, -30.0); b[k] = -0.16
    # 14 strong edges, all orientations
    for e in EDGES: uni(14, e, 2.0)
    uni(14, BLACK, -30.0); b[14] = -0.5
    # 15 smooth non-black tissue
    for e in EDGES: uni(15, e, -4.0)
    uni(15, BLACK, -30.0); b[15] = 0.6
    # 16/17 bright-line / dark-gap energy
    uni(16, ON, 5.0); uni(16, BLACK, -30.0); b[16] = -0.1
    uni(17, OFF, 5.0); uni(17, BLACK, -30.0); b[17] = -0.1
    # 18 fine detail
    uni(18, LP, 3.0); uni(18, LN, 3.0); uni(18, BLACK, -30.0); b[18] = -0.06
    # 20 diaphragm-type edge (dark above, bright below), read in row 2
    row(20, HEN, 1, 5.0); row(20, D40, 0, 2.5); row(20, BR60, 2, 2.5)
    uni(20, BLACK, -30.0); b[20] = -1.0
    # lung borders, bright-left / dark-right:
    #   2 column 0 (right chest wall -> right lung), 22 column 2 (heart -> left lung)
    for k in (2, 22):
        col(k, VEP, 1, 5.0); col(k, BR60, 0, 2.5); col(k, D40, 2, 2.5)
        uni(k, BLACK, -30.0); b[k] = -1.0
    # lung borders, dark-left / bright-right:
    #   7 column 1 (right lung -> mediastinum), 21 column 3 (left lung -> left chest wall)
    for k in (7, 21):
        col(k, VEN, 1, 5.0); col(k, D40, 0, 2.5); col(k, BR60, 2, 2.5)
        uni(k, BLACK, -30.0); b[k] = -1.0
    # 28 coarse step: bright left -> dark right (medial cells only)
    col(28, MEAN, 0, 6.0); col(28, MEAN, 2, -6.0); uni(28, BLACK, -30.0); b[28] = -0.15
    # 29 coarse step: dark left -> bright right (medial cells only)
    col(29, MEAN, 0, -6.0); col(29, MEAN, 2, 6.0); uni(29, BLACK, -30.0); b[29] = -0.15
    # 30 lenient smooth non-black tissue
    for e in EDGES: uni(30, e, -4.0)
    uni(30, BLACK, -30.0); b[30] = 1.0

    # ---- PROBES ----
    # coarse vertical step, dark above -> bright below (coarse diaphragm):
    #   24 read in row 2 medial, 25 read in row 2 lateral
    for k in (24, 25):
        row(k, MEAN, 0, -6.0); row(k, MEAN, 2, 6.0); uni(k, BLACK, -30.0); b[k] = -0.15
    # 26 coarse vertical step, bright above -> dark below (medial cells)
    row(26, MEAN, 0, 6.0); row(26, MEAN, 2, -6.0); uni(26, BLACK, -30.0); b[26] = -0.15
    # 3, 5, 6, 19, 23, 27, 31 unused

    # ---------------- fc ----------------
    LUNG_E = np.array([[0.0, 0.0, 0.0, 0.0],
                       [0.5, 1.0, 1.0, 0.5],
                       [0.75, 1.0, 1.0, 0.75],
                       [0.0, 0.0, 0.0, 0.0]])
    LUNG_S = np.array([[0.0, 0.0, 0.0, 0.0],
                       [0.5, 1.0, 1.0, 0.5],
                       [0.5, 1.0, 1.0, 0.5],
                       [0.0, 0.0, 0.0, 0.0]])

    def cells(entries):
        m = np.zeros((4, 4))
        for (r, c) in entries:
            m[r, c] = 1.0
        return m

    MEDIAL = cells([(1, 1), (1, 2), (2, 1), (2, 2)])
    COL0 = cells([(1, 0), (2, 0)])
    COL1 = cells([(1, 1), (2, 1)])
    COL2 = cells([(1, 2), (2, 2)])
    COL3 = cells([(1, 3), (2, 3)])
    ROW2 = cells([(2, 0), (2, 1), (2, 2), (2, 3)])
    R2M = cells([(2, 1), (2, 2)])
    R2L = cells([(2, 0), (2, 3)])
    ZERO = np.zeros((4, 4))

    T = 0.1     # token weight for probes
    SIL_D = 6.0 # diaphragm edge weight, tripled from 2 (single test)
    SIL_B = 3.0 # lung-border weight, tripled from 1 (single test)
    plan = {
        0: (-1.0, LUNG_E),
        1: (2.0, LUNG_S),
        4: (3.0, LUNG_S),
        8: (-2.0, LUNG_E), 9: (-2.0, LUNG_E),
        10: (-2.0, LUNG_E), 11: (-1.0, LUNG_E), 12: (-1.0, LUNG_E), 13: (-1.0, LUNG_E),
        14: (-2.0, LUNG_E),
        15: (6.0, LUNG_S),
        16: (-1.0, LUNG_E), 17: (-2.0, LUNG_E), 18: (-1.0, LUNG_E),
        20: (-SIL_D, ROW2),
        # four lung borders, each read only in the column where it is a lung border
        2: (-SIL_B, COL0), 7: (-SIL_B, COL1), 22: (-SIL_B, COL2), 21: (-SIL_B, COL3),
        28: (-1.0, MEDIAL), 29: (-1.0, MEDIAL),
        30: (2.0, LUNG_S),
        # probes at token weight
        24: (-T, R2M), 25: (-T, R2L), 26: (-T, MEDIAL),
        3: (0.0, ZERO), 5: (0.0, ZERO), 6: (0.0, ZERO), 19: (0.0, ZERO),
        23: (0.0, ZERO), 27: (0.0, ZERO), 31: (0.0, ZERO),
    }
    S = 0.2
    fcw = np.zeros((1, 512), dtype=np.float64)
    for k in range(32):
        s, m = plan[k]
        fcw[0, k * 16:(k + 1) * 16] = (S * s * m).reshape(-1)
    fcb = np.array([2.3], dtype=np.float64)

    return {
        "conv1.weight": c1w.astype(np.float32),
        "conv1.bias": c1b.astype(np.float32),
        "conv2.weight": W.astype(np.float32),
        "conv2.bias": b.astype(np.float32),
        "fc.weight": fcw.astype(np.float32),
        "fc.bias": fcb.astype(np.float32),
    }
