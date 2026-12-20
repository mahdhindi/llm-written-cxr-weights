# weights_examples_practice_final.py   (identical weights to practice passes 7, 8 and 9)
import numpy as np
import math


def make_weights():
    # ---------------- conv1: 16 hand-designed 5x5 filters ----------------
    g1 = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0          # binomial blur
    d1 = np.array([-1.0, -2.0, 0.0, 2.0, 1.0]) / 3.0          # smoothed derivative
    G = np.outer(g1, g1)                                      # blur, sums to 1
    Ky = np.outer(d1, g1)                                     # + if brighter below
    Kx = np.outer(g1, d1)                                     # + if brighter to the right
    Kd1 = (Kx + Ky) / math.sqrt(2.0)
    Kd2 = (Kx - Ky) / math.sqrt(2.0)
    Lap = -np.ones((5, 5)) / 16.0                             # centre-surround
    Lap[1:4, 1:4] = 1.0 / 9.0

    w1 = np.zeros((16, 1, 5, 5), dtype=np.float64)
    b1 = np.zeros(16, dtype=np.float64)

    w1[0, 0] = G                                              # 0: brightness B
    w1[1, 0] = -3.0 * G; b1[1] = 3.0 * 0.48                   # 1: D48
    w1[2, 0] = -3.0 * G; b1[2] = 3.0 * 0.32                   # 2: D32
    w1[3, 0] = -8.0 * G; b1[3] = 8.0 * 0.15                   # 3: D15 (near black)
    w1[4, 0] = 3.0 * G;  b1[4] = -3.0 * 0.42                  # 4: U42
    w1[5, 0] = 3.0 * G;  b1[5] = -3.0 * 0.60                  # 5: U60
    EG = 4.0
    EB = -0.1
    w1[6, 0] = EG * Ky;    b1[6] = EB                         # 6: brighter below
    w1[7, 0] = -EG * Ky;   b1[7] = EB                         # 7: brighter above
    w1[8, 0] = EG * Kx;    b1[8] = EB                         # 8: brighter right
    w1[9, 0] = -EG * Kx;   b1[9] = EB                         # 9: brighter left
    w1[10, 0] = 6.0 * Lap;  b1[10] = -0.1                     # 10: small bright detail
    w1[11, 0] = -6.0 * Lap; b1[11] = -0.1                     # 11: small dark detail
    w1[12, 0] = EG * Kd1;  b1[12] = EB                        # 12-15: diagonal edges
    w1[13, 0] = -EG * Kd1; b1[13] = EB
    w1[14, 0] = EG * Kd2;  b1[14] = EB
    w1[15, 0] = -EG * Kd2; b1[15] = EB

    # ---------------- conv2: 32 combinations ----------------
    w2 = np.zeros((32, 16, 3, 3), dtype=np.float64)
    b2 = np.zeros(32, dtype=np.float64)

    def A(k, c, w):            # 3x3 average of conv1 channel c, weight w
        w2[k, c, :, :] += w / 9.0

    def C(k, c, w):            # centre tap only
        w2[k, c, 1, 1] += w

    def ROW(k, c, r, w):       # mean over one kernel row
        w2[k, c, r, :] += w / 3.0

    def COL(k, c, j, w):       # mean over one kernel column
        w2[k, c, :, j] += w / 3.0

    EDGES = [6, 7, 8, 9, 12, 13, 14, 15]

    A(0, 0, 1.0)                                   # 0: mean brightness
    A(1, 1, 1.0)                                   # 1: D48
    A(2, 2, 1.0)                                   # 2: D32
    A(3, 3, 1.0)                                   # 3: near-black
    A(4, 4, 1.0)                                   # 4: U42
    A(5, 5, 1.0)                                   # 5: U60
    A(6, 1, 1.0); A(6, 3, -1.3)                    # 6: dark-not-black tent (wide)
    A(7, 2, 1.0); A(7, 3, -0.85)                   # 7: dark-not-black tent (deep)
    b2[8] = 1.0; A(8, 1, -2.0); A(8, 5, -3.0)      # 8: smooth haze
    for c in EDGES:
        A(8, c, -0.5)
    b2[9] = 1.0; A(9, 1, -2.0); A(9, 5, -3.0)      # 9: grey band
    A(10, 6, 1.0); A(10, 7, 1.0)                   # 10: horizontal-edge energy
    A(11, 8, 1.0)                                  # 11: vertical edge, brighter right
    A(12, 9, 1.0)                                  # 12: vertical edge, brighter left
    for c in [12, 13, 14, 15]:
        A(13, c, 1.0)                              # 13: diagonal-edge energy
    A(14, 10, 1.0); A(14, 11, 1.0)                 # 14: fine texture
    for c in EDGES:
        A(15, c, 1.0)                              # 15: rib edges in aerated lung
    A(15, 4, -1.2); A(15, 3, -3.0)
    for c in EDGES:
        A(16, c, 1.0)                              # 16: dark AND edges
    A(16, 2, 1.0); A(16, 3, -1.5); b2[16] = -0.5
    ROW(17, 6, 1, 1.0); b2[17] = -0.8              # 17: crisp diaphragm (dark above)
    ROW(18, 6, 0, 1.0); ROW(18, 7, 1, 0.5); ROW(18, 7, 2, 0.5); b2[18] = -0.3   # 18: rib pattern
    COL(19, 8, 1, 1.0); b2[19] = -0.6              # 19: crisp vertical border, brighter right
    COL(20, 9, 1, 1.0); b2[20] = -0.6              # 20: crisp vertical border, brighter left
    A(21, 0, 3.0); b2[21] = -2.25                  # 21: very bright (>0.75)  (spare, zero fc weight)
    # ---- coarse silhouette-contrast probes ----
    ROW(22, 0, 2, 3.0); ROW(22, 0, 0, -3.0); b2[22] = -0.15   # 22: coarse gradient, brighter below
    ROW(23, 0, 0, 3.0); ROW(23, 0, 2, -3.0); b2[23] = -0.15   # 23: coarse gradient, brighter above (spare)
    COL(24, 0, 2, 3.0); COL(24, 0, 0, -3.0); b2[24] = -0.15   # 24: coarse gradient, brighter right
    COL(25, 0, 0, 3.0); COL(25, 0, 2, -3.0); b2[25] = -0.15   # 25: coarse gradient, brighter left
    # ---- remaining spare probes (zero fc weight) ----
    A(26, 0, -3.0 * 9.0 / 8.0); C(26, 0, 3.0 + 3.0 / 8.0); b2[26] = -0.1    # 26: coarse bright blob
    A(27, 0, 3.0 * 9.0 / 8.0); C(27, 0, -3.0 - 3.0 / 8.0); b2[27] = -0.1    # 27: coarse dark blob
    A(28, 10, 1.0)                                 # 28: fine bright detail
    A(29, 11, 1.0)                                 # 29: fine dark detail
    A(30, 6, 1.0)                                  # 30: brighter-below edges
    A(31, 7, 1.0)                                  # 31: brighter-above edges

    # ---------------- fc: spatial masks x group weights ----------------
    fc = np.zeros((1, 512), dtype=np.float64)

    def put(unit, mask, gw):
        m = np.array(mask, dtype=np.float64)
        s = m.sum()
        for r in range(4):
            for c in range(4):
                fc[0, unit * 16 + r * 4 + c] += gw * m[r, c] / s

    M_CENTRE = [[0, 0, 0, 0],
                [0, 1, 1, 0],
                [0, 1, 1, 0],
                [0, 0, 0, 0]]
    M_LUNG = [[0, 0, 0, 0],
              [0.5, 1, 1, 0.5],
              [0.5, 1, 1, 0.5],
              [0, 0, 0, 0]]
    M_DIAPH = [[0, 0, 0, 0],
               [0, 0, 0, 0],
               [0.5, 1, 1, 0.5],
               [0.3, 0.6, 0.6, 0.3]]
    M_COL0 = [[0, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]]
    M_COL1 = [[0, 0, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]]
    M_COL2 = [[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 1, 0], [0, 0, 0, 0]]
    M_COL3 = [[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 0]]

    # evidence for NORMAL (negative)
    # darkness group: half weight tested in pass 12 (+0.006 like-for-like), kept at full weight
    DARK = 1.0
    put(1, M_CENTRE, -3.0 * DARK)  # dark central lung
    put(6, M_LUNG, -1.5 * DARK)    # dark-but-not-black lung, wide band
    put(7, M_LUNG, -4.0 * DARK)    # clearly dark lung
    # rib-edge group: double weight tested in pass 14 (-0.001 like-for-like), kept at original weight
    RIB = 1.0
    put(15, M_LUNG, -2.5 * RIB)    # rib edges in aerated lung
    put(16, M_LUNG, -2.0 * RIB)    # dark AND ribbed
    put(10, M_LUNG, -0.5 * RIB)    # horizontal-edge energy
    put(13, M_LUNG, -0.3 * RIB)    # diagonal-edge energy
    put(18, M_LUNG, -1.5 * RIB)    # rib pattern
    put(17, M_DIAPH, -3.0)     # crisp diaphragm
    put(19, M_COL1, -2.0)      # crisp right heart border
    put(20, M_COL2, -2.0)      # crisp left heart border
    put(20, M_COL0, -1.0)      # crisp inner chest wall, image left
    put(19, M_COL3, -1.0)      # crisp inner chest wall, image right
    # coarse silhouette contrast: added in pass 4 (+0.021, +0.028, +0.039 on the three blocks),
    # doubled in pass 7 (+0.013, +0.016, +0.015); triple tested in pass 13
    # (+0.008 like-for-like, below the keep rule), so it stays at double.
    SIL = 2.0
    put(24, M_COL1, -4.0 * SIL)   # right heart border: lung -> mediastinum, brighter right
    put(25, M_COL2, -4.0 * SIL)   # left heart border: mediastinum -> lung, brighter left
    put(25, M_COL0, -2.0 * SIL)   # chest wall -> lung, image left
    put(24, M_COL3, -2.0 * SIL)   # lung -> chest wall, image right
    put(22, M_DIAPH, -4.0 * SIL)  # lung above diaphragm / liver, brighter below
    # evidence for PNEUMONIA (positive)
    # haze group bracketed: HAZE = 0 lost 0.015 (pass 10), HAZE = 2 gained nothing (pass 11)
    HAZE = 1.0
    put(8, M_CENTRE, 2.0 * HAZE)   # smooth mid-grey haze
    put(9, M_CENTRE, 1.0 * HAZE)   # grey band
    put(0, M_CENTRE, 1.0)          # central brightness

    # bias: +4.6, set in pass 7 and held over three blocks
    # (sensitivity 0.79-0.81, specificity 0.75-0.83 at P = 0.5)
    fcb = np.array([4.6], dtype=np.float64)

    return {
        "conv1.weight": w1.astype(np.float32),
        "conv1.bias": b1.astype(np.float32),
        "conv2.weight": w2.astype(np.float32),
        "conv2.bias": b2.astype(np.float32),
        "fc.weight": fc.astype(np.float32),
        "fc.bias": fcb.astype(np.float32),
    }
