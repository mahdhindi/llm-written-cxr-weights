# weights_diag_v2.py
import numpy as np
import math

def make_weights():
    # ---------------- conv1 (unchanged from v1) ----------------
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

    # 0 NEW relative (Weber) contrast: edge energy exceeds half the local brightness
    for e in EDGES: uni(0, e, 3.0)
    uni(0, MEAN, -1.5); uni(0, BLACK, -30.0)
    # 1 NEW smooth and not dark (excludes background air)
    for e in EDGES: uni(1, e, -4.0)
    uni(1, D40, -6.0); uni(1, BLACK, -30.0); b[1] = 0.6
    # 2 NEW smooth and mid-grey (haze proper)
    for e in EDGES: uni(2, e, -4.0)
    uni(2, D40, -6.0); uni(2, BR60, -6.0); uni(2, BLACK, -30.0); b[2] = 0.6
    # 3 NEW smooth and bright (monitor)
    for e in EDGES: uni(3, e, -4.0)
    uni(3, MEAN, 5.0); b[3] = -2.5
    # 4 bright tissue (monitor)
    uni(4, MEAN, 5.0); b[4] = -2.75
    # 5, 6, 23 non-black indicator; 5 and 23 form a cancelling probe pair
    for k in (5, 6, 23):
        uni(k, BLACK, -1.667); b[k] = 0.5
    # 7 haze: mid-grey and low edge energy
    uni(7, D40, -7.5); uni(7, BR60, -7.5); b[7] = 0.5
    for e in EDGES: uni(7, e, -0.75)
    # 8 NEW coarse bright horizontal band (rib) on the blurred brightness map
    row(8, MEAN, 1, 8.0); row(8, MEAN, 0, -4.0); row(8, MEAN, 2, -4.0)
    uni(8, BLACK, -30.0); b[8] = -0.1
    # 9 NEW coarse dark horizontal band (interspace)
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
    # 26 strong bright lines
    uni(26, ON, 5.0); uni(26, BLACK, -30.0); b[26] = -0.25
    # 27 dark and smooth (air outside body)
    uni(27, MEAN, -5.0); uni(27, BLACK, -20.0); b[27] = 2.25
    for e in EDGES: uni(27, e, -4.0)
    # 28 NEW coarse step: bright left -> dark right
    col(28, MEAN, 0, 6.0); col(28, MEAN, 2, -6.0); uni(28, BLACK, -30.0); b[28] = -0.15
    # 29 NEW coarse step: dark left -> bright right
    col(29, MEAN, 0, -6.0); col(29, MEAN, 2, 6.0); uni(29, BLACK, -30.0); b[29] = -0.15
    # 30 NEW lenient smooth non-black tissue
    for e in EDGES: uni(30, e, -4.0)
    uni(30, BLACK, -30.0); b[30] = 1.0
    # 31 plain brightness (monitor)
    uni(31, MEAN, 1.0)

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
    ZERO = np.zeros((4, 4))

    plan = {
        0: (-1.0, LUNG),    # relative contrast -> normal
        1: (1.0, LUNG),     # smooth, not dark -> pneumonia
        2: (0.5, LUNG),     # smooth mid-grey -> pneumonia
        3: (0.0, ZERO), 4: (0.0, ZERO),
        5: (1.0, MID),      # probe (+)
        6: (0.0, ZERO),
        7: (1.0, LUNG),
        8: (-1.0, LUNG), 9: (-1.0, LUNG),
        10: (-2.0, LUNG), 11: (-1.0, LUNG), 12: (-1.0, LUNG), 13: (-1.0, LUNG),
        14: (-2.0, LUNG), 15: (3.0, LUNG),
        16: (-1.0, LUNG), 17: (-2.0, LUNG), 18: (-1.0, LUNG),
        19: (-0.5, LUNG), 20: (-2.0, LOWER), 21: (-1.0, MID), 22: (-1.0, MID),
        23: (-1.0, MID),    # probe (-), cancels channel 5 exactly
        24: (-2.0, LUNG), 25: (-1.0, LUNG), 26: (-1.0, LUNG),
        27: (0.5, LUNG),
        28: (-0.5, LUNG), 29: (-0.5, LUNG),
        30: (1.0, LUNG),
        31: (0.0, ZERO),
    }
    S = 0.5
    fcw = np.zeros((1, 512), dtype=np.float64)
    for k in range(32):
        s, m = plan[k]
        fcw[0, k * 16:(k + 1) * 16] = (S * s * m).reshape(-1)
    fcb = np.array([6.5], dtype=np.float64)

    return {
        "conv1.weight": c1w.astype(np.float32),
        "conv1.bias": c1b.astype(np.float32),
        "conv2.weight": W.astype(np.float32),
        "conv2.bias": b.astype(np.float32),
        "fc.weight": fcw.astype(np.float32),
        "fc.bias": fcb.astype(np.float32),
    }
