# weights_diag_v1.py
import numpy as np
import math


def make_weights():
    # ---------------- conv1 ----------------
    S = 4.0
    T = [0.06, 0.20, 0.34, 0.48, 0.62, 0.76]
    g1 = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
    d1 = np.array([-1.0, -2.0, 0.0, 2.0, 1.0]) / 3.0
    r1 = np.array([-0.5, 0.0, 1.0, 0.0, -0.5])
    G = np.outer(g1, g1)        # blur, sums to 1
    KH = np.outer(d1, g1)       # + when bright below
    KV = np.outer(g1, d1)       # + when bright to the right
    RH = np.outer(r1, g1)       # horizontal bright ridge
    RV = np.outer(g1, r1)       # vertical bright ridge
    LAP = np.zeros((5, 5))
    LAP[1:4, 1:4] = -1.0 / 8.0
    LAP[2, 2] = 1.0

    w1 = np.zeros((16, 1, 5, 5))
    b1 = np.zeros(16)
    for i, t in enumerate(T):                 # 0..5 darker-than ladder
        w1[i, 0] = -S * G
        b1[i] = S * t
    w1[6, 0] = 6.0 * KH;   b1[6] = -0.24      # Eh+
    w1[7, 0] = -6.0 * KH;  b1[7] = -0.24      # Eh-
    w1[8, 0] = 6.0 * KV;   b1[8] = -0.24      # Ev+
    w1[9, 0] = -6.0 * KV;  b1[9] = -0.24      # Ev-
    w1[10, 0] = 8.0 * RH;  b1[10] = -0.40     # rib ridge
    w1[11, 0] = -8.0 * RH; b1[11] = -0.40     # intercostal valley
    w1[12, 0] = 8.0 * RV;  b1[12] = -0.40     # vertical ridge
    w1[13, 0] = 10.0 * LAP;  b1[13] = -0.20   # fine bright detail
    w1[14, 0] = -10.0 * LAP; b1[14] = -0.20   # fine dark detail
    w1[15, 0] = S * G;     b1[15] = -S * 0.65 # bright (max-based)

    # ---------------- conv2 ----------------
    (D06, D20, D34, D48, D62, D76, EHP, EHN, EVP, EVN,
     RHP, RHN, RVP, LPP, LPN, W65) = range(16)
    k = 1.0 / (S * 0.14)
    kb = 1.0 / (S * 0.06)
    w2 = np.zeros((32, 16, 3, 3))
    b2 = np.zeros(32)

    def ctr(o, terms, scale=1.0):
        for ch, v in terms:
            w2[o, ch, 1, 1] += scale * v

    def nine(o, terms, scale=1.0):
        for ch, v in terms:
            w2[o, ch, :, :] += scale * v

    EDG = [(EHP, 1.0), (EHN, 1.0), (EVP, 1.0), (EVN, 1.0)]
    DK = [(D06, k), (D20, -k), (D34, -k), (D48, k)]   # flat on [.20,.34]
    DM = [(D20, k), (D34, -k), (D48, -k), (D62, k)]   # flat on [.34,.48]
    DG = [(D34, k), (D48, -k), (D62, -k), (D76, k)]   # flat on [.48,.62]
    MG = [(D20, k), (D34, -k), (D62, -k), (D76, k)]   # flat on [.34,.62]
    DW = [(D06, k), (D20, -k), (D48, -k), (D62, k)]   # flat on [.20,.48]
    DC = [(D48, k), (D34, -k), (D06, -kb)]            # dark (<.34..48), 0 on black
    BR = [(D62, k), (D76, -k)]                        # +bias 1 -> bright ramp .62-.76

    ctr(0, [(D06, kb)])                                   # black padding
    ctr(1, [(D06, k), (D20, -2 * k), (D34, k)])           # band 0.20
    ctr(2, [(D20, k), (D34, -2 * k), (D48, k)])           # band 0.34
    ctr(3, [(D34, k), (D48, -2 * k), (D62, k)])           # band 0.48
    ctr(4, [(D48, k), (D62, -2 * k), (D76, k)])           # band 0.62
    ctr(5, BR); b2[5] = 1.0                               # bright
    ctr(6, [(EHP, 0.5), (EHN, 0.5)])                      # horizontal edges
    ctr(7, [(EVP, 0.5), (EVN, 0.5)])                      # vertical edges
    ctr(8, EDG); b2[8] = -0.9                             # strong edges
    nine(9, EDG, -2.0 / 9.0); ctr(9, [(D06, -kb)]); b2[9] = 1.0   # smooth, non-black
    ctr(10, MG); nine(10, EDG, -2.0 / 9.0)                # smooth mid-grey
    ctr(11, EDG, 0.5); ctr(11, DK, 2.0); b2[11] = -2.0    # edges in dark lung
    ctr(12, EDG, 0.5); ctr(12, DM, 2.0); b2[12] = -2.0    # edges in mid-dark
    ctr(13, EDG, 0.5); ctr(13, DG, 2.0); b2[13] = -2.0    # edges in grey
    ctr(14, DK); nine(14, EDG, -2.0 / 9.0)                # smooth dark (background)
    ctr(15, [(RHP, 0.5)])                                 # rib ridge
    ctr(16, [(RHN, 0.5)])                                 # intercostal valley
    ctr(17, [(RVP, 0.5)])                                 # vertical ridge
    ctr(18, [(LPP, 0.5), (LPN, 0.5)])                     # fine texture
    ctr(19, [(LPP, 0.7), (LPN, 0.7)]); ctr(19, EDG, -0.4) # texture without edges
    ctr(20, [(W65, 0.5)])                                 # bright bone
    for ch, v in DC:                                      # coarse borders
        for j in range(3):
            w2[21, ch, 0, j] += v / 3.0; w2[21, ch, 2, j] -= v / 3.0   # dark above
            w2[22, ch, 2, j] += v / 3.0; w2[22, ch, 0, j] -= v / 3.0   # dark below
            w2[23, ch, j, 0] += v / 3.0; w2[23, ch, j, 2] -= v / 3.0   # dark left
            w2[24, ch, j, 2] += v / 3.0; w2[24, ch, j, 0] -= v / 3.0   # dark right
    b2[21] = b2[22] = b2[23] = b2[24] = -0.3
    ctr(25, BR); nine(25, EDG, -2.0 / 9.0); b2[25] = 1.0  # smooth bright
    ctr(26, DC)                                           # dark non-black area
    nine(27, DC, 3.0 / 9.0); b2[27] = -2.0                # solid dark core
    ctr(28, [(LPP, 0.5), (LPN, 0.5)]); ctr(28, MG, 2.0)
    ctr(28, EDG, -0.3); b2[28] = -2.0                     # texture in grey parenchyma
    ctr(29, [(EHP, 0.5), (EHN, 0.5)]); ctr(29, DW, 2.0); b2[29] = -2.0  # rib edges in aerated lung
    ctr(30, [(EVP, 0.5), (EVN, 0.5)]); ctr(30, DW, 2.0); b2[30] = -2.0  # borders of aerated lung
    ctr(31, [(W65, 0.5), (D34, k), (D20, -k), (D06, -kb)]); b2[31] = -1.0  # white rib + dark lung

    # ---------------- fc ----------------
    L = np.array([[0.2, 0.5, 0.5, 0.2],
                  [0.7, 1.0, 1.0, 0.7],
                  [0.7, 1.0, 1.0, 0.7],
                  [0.3, 0.4, 0.4, 0.3]])
    C = np.array([[0.0, 0.0, 0.0, 0.0],
                  [0.6, 1.0, 1.0, 0.6],
                  [0.6, 1.0, 1.0, 0.6],
                  [0.0, 0.0, 0.0, 0.0]])
    I = np.array([[0.0, 0.0, 0.0, 0.0],
                  [0.0, 1.0, 1.0, 0.0],
                  [0.0, 1.0, 1.0, 0.0],
                  [0.0, 0.0, 0.0, 0.0]])
    LOW = np.array([[0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [1.0, 1.0, 1.0, 1.0],
                    [1.0, 1.0, 1.0, 1.0]])
    plan = {
        1: (-1.0, L), 2: (-1.0, L), 3: (1.0, L), 4: (1.0, L),
        6: (-0.5, C), 8: (-1.0, C),
        10: (1.5, L), 11: (-1.5, L), 12: (-0.5, L), 13: (0.5, L),
        14: (1.0, L), 15: (-0.3, C), 16: (-0.3, C),
        19: (0.3, I), 21: (-0.5, LOW), 23: (-0.5, C), 24: (-0.5, C),
        25: (0.3, C), 26: (-1.0, L), 27: (-0.5, I), 28: (0.5, I),
        29: (-1.0, L), 30: (-0.5, C), 31: (-1.5, L),
    }
    gscale = 0.3
    fcw = np.zeros((32, 4, 4))
    for ch, (a, M) in plan.items():
        fcw[ch] = gscale * a * M
    fc_w = fcw.reshape(1, 512)          # index = channel*16 + row*4 + col
    fc_b = np.array([3.5])

    return {
        "conv1.weight": w1.astype(np.float32),
        "conv1.bias": b1.astype(np.float32),
        "conv2.weight": w2.astype(np.float32),
        "conv2.bias": b2.astype(np.float32),
        "fc.weight": fc_w.astype(np.float32),
        "fc.bias": fc_b.astype(np.float32),
    }
