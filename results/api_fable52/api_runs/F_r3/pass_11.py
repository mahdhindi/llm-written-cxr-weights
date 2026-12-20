# weights_diag_v11.py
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

    # relative (Weber) contrast: 0 medial copy, 31 lateral copy
    for k in (0, 31):
        for e in EDGES: uni(k, e, 3.0)
        uni(k, MEAN, -1.5); uni(k, BLACK, -30.0)
    # 1 smooth and not dark
    for e in EDGES: uni(1, e, -4.0)
    uni(1, D40, -6.0); uni(1, BLACK, -30.0); b[1] = 0.6
    # 4 strict smooth non-black tissue
    for e in EDGES: uni(4, e, -4.0)
    uni(4, BLACK, -30.0); b[4] = 0.4
    # coarse bright horizontal band (rib): 8 medial, 5 row-1 lateral, 6 row-2 lateral
    for k in (8, 5, 6):
        row(k, MEAN, 1, 8.0); row(k, MEAN, 0, -4.0); row(k, MEAN, 2, -4.0)
        uni(k, BLACK, -30.0); b[k] = -0.1
    # coarse dark horizontal band (interspace): 9 medial, 2 row-1 lateral, 3 row-2 lateral
    for k in (9, 2, 3):
        row(k, MEAN, 1, -8.0); row(k, MEAN, 0, 4.0); row(k, MEAN, 2, 4.0)
        uni(k, BLACK, -30.0); b[k] = -0.1
    # horizontal edge energy: 10 medial, 26 row-1 lateral, 27 row-2 lateral
    for k in (10, 26, 27):
        uni(k, HEP, 4.0); uni(k, HEN, 4.0); uni(k, BLACK, -30.0); b[k] = -0.16
    # 11-13 edge energy for the other three orientations
    for k, (p, n) in zip([11, 12, 13], [(6, 7), (8, 9), (10, 11)]):
        uni(k, p, 4.0); uni(k, n, 4.0); uni(k, BLACK, -30.0); b[k] = -0.16
    # strong edges, all orientations: 14 medial copy, 23 lateral copy
    for k in (14, 23):
        for e in EDGES: uni(k, e, 2.0)
        uni(k, BLACK, -30.0); b[k] = -0.5
    # 15 smooth non-black tissue
    for e in EDGES: uni(15, e, -4.0)
    uni(15, BLACK, -30.0); b[15] = 0.6
    # 16/17 bright-line / dark-gap energy
    uni(16, ON, 5.0); uni(16, BLACK, -30.0); b[16] = -0.1
    uni(17, OFF, 5.0); uni(17, BLACK, -30.0); b[17] = -0.1
    # 18 fine detail
    uni(18, LP, 3.0); uni(18, LN, 3.0); uni(18, BLACK, -30.0); b[18] = -0.06
    # diaphragm-type edge (dark above, bright below): 20 row-2 medial, 25 row-2 lateral
    for k in (20, 25):
        row(k, HEN, 1, 5.0); row(k, D40, 0, 2.5); row(k, BR60, 2, 2.5)
        uni(k, BLACK, -30.0); b[k] = -1.0
    # 22 bright-left / dark-right border
    col(22, VEP, 1, 5.0); col(22, BR60, 0, 2.5); col(22, D40, 2, 2.5)
    uni(22, BLACK, -30.0); b[22] = -1.0
    # coarse step, bright left -> dark right: 28 medial, 7 row-1 lateral, 19 row-2 lateral
    for k in (28, 7, 19):
        col(k, MEAN, 0, 6.0); col(k, MEAN, 2, -6.0); uni(k, BLACK, -30.0); b[k] = -0.15
    # coarse step, dark left -> bright right: 29 medial, 21 row-1 lateral, 24 row-2 lateral
    for k in (29, 21, 24):
        col(k, MEAN, 0, -6.0); col(k, MEAN, 2, 6.0); uni(k, BLACK, -30.0); b[k] = -0.15
    # 30 lenient smooth non-black tissue
    for e in EDGES: uni(30, e, -4.0)
    uni(30, BLACK, -30.0); b[30] = 1.0

    # ---------------- fc ----------------
    # same masks as pass 10 (upper-lateral cells at 0.25)
    LUNG_E = np.array([[0.0, 0.0, 0.0, 0.0],
                       [0.25, 1.0, 1.0, 0.25],
                       [0.75, 1.0, 1.0, 0.75],
                       [0.0, 0.0, 0.0, 0.0]])
    LUNG_S = np.array([[0.0, 0.0, 0.0, 0.0],
                       [0.25, 1.0, 1.0, 0.25],
                       [0.5, 1.0, 1.0, 0.5],
                       [0.0, 0.0, 0.0, 0.0]])

    def cells(entries):
        m = np.zeros((4, 4))
        for (r, c) in entries:
            m[r, c] = 1.0
        return m

    MEDIAL = cells([(1, 1), (1, 2), (2, 1), (2, 2)])
    R1L = cells([(1, 0), (1, 3)])          # row 1 lateral (LUNG_E weight 0.25)
    R2L = cells([(2, 0), (2, 3)])          # row 2 lateral (LUNG_E weight 0.75)
    R2M = cells([(2, 1), (2, 2)])          # row 2 medial
    LAT_E = LUNG_E - MEDIAL
    MID = cells([(1, 0), (1, 1), (1, 2), (1, 3), (2, 0), (2, 1), (2, 2), (2, 3)])
    U = 0.25   # upper-lateral edge-mask weight
    L = 0.75   # lower-lateral edge-mask weight

    plan = {
        # relative contrast (weight -1 x LUNG_E), split medial / lateral
        0: (-1.0, MEDIAL), 31: (-1.0, LAT_E),
        1: (2.0, LUNG_S),
        4: (3.0, LUNG_S),
        # coarse rib band (weight -2 x LUNG_E), split three ways
        8: (-2.0, MEDIAL), 5: (-2.0 * U, R1L), 6: (-2.0 * L, R2L),
        # coarse interspace band (weight -2 x LUNG_E), split three ways
        9: (-2.0, MEDIAL), 2: (-2.0 * U, R1L), 3: (-2.0 * L, R2L),
        # horizontal edge energy (weight -2 x LUNG_E), split three ways
        10: (-2.0, MEDIAL), 26: (-2.0 * U, R1L), 27: (-2.0 * L, R2L),
        11: (-1.0, LUNG_E), 12: (-1.0, LUNG_E), 13: (-1.0, LUNG_E),
        14: (-2.0, MEDIAL), 23: (-2.0, LAT_E),
        15: (6.0, LUNG_S),
        16: (-1.0, LUNG_E), 17: (-2.0, LUNG_E), 18: (-1.0, LUNG_E),
        # diaphragm edge (weight -2 on row 2), split medial / lateral
        20: (-2.0, R2M), 25: (-2.0, R2L),
        22: (-1.0, MID),
        # coarse steps (weight -1 x LUNG_E), split three ways
        28: (-1.0, MEDIAL), 7: (-1.0 * U, R1L), 19: (-1.0 * L, R2L),
        29: (-1.0, MEDIAL), 21: (-1.0 * U, R1L), 24: (-1.0 * L, R2L),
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
