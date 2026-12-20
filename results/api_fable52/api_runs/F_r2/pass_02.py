# weights_diag_v2.py
import numpy as np
import math


def make_weights():
    # ---------------- conv1 (unchanged from v1) ----------------
    S = 4.0
    T = [0.06, 0.20, 0.34, 0.48, 0.62, 0.76]
    g1 = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
    d1 = np.array([-1.0, -2.0, 0.0, 2.0, 1.0]) / 3.0
    r1 = np.array([-0.5, 0.0, 1.0, 0.0, -0.5])
    G = np.outer(g1, g1)
    KH = np.outer(d1, g1)
    KV = np.outer(g1, d1)
    RH = np.outer(r1, g1)
    RV = np.outer(g1, r1)
    LAP = np.zeros((5, 5))
    LAP[1:4, 1:4] = -1.0 / 8.0
    LAP[2, 2] = 1.0

    w1 = np.zeros((16, 1, 5, 5))
    b1 = np.zeros(16)
    for i, t in enumerate(T):
        w1[i, 0] = -S * G
        b1[i] = S * t
    w1[6, 0] = 6.0 * KH;   b1[6] = -0.24
    w1[7, 0] = -6.0 * KH;  b1[7] = -0.24
    w1[8, 0] = 6.0 * KV;   b1[8] = -0.24
    w1[9, 0] = -6.0 * KV;  b1[9] = -0.24
    w1[10, 0] = 8.0 * RH;  b1[10] = -0.40
    w1[11, 0] = -8.0 * RH; b1[11] = -0.40
    w1[12, 0] = 8.0 * RV;  b1[12] = -0.40
    w1[13, 0] = 10.0 * LAP;  b1[13] = -0.20
    w1[14, 0] = -10.0 * LAP; b1[14] = -0.20
    w1[15, 0] = S * G;     b1[15] = -S * 0.65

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
    DK = [(D06, k), (D20, -k), (D34, -k), (D48, k)]
    DM = [(D20, k), (D34, -k), (D48, -k), (D62, k)]
    DG = [(D34, k), (D48, -k), (D62, -k), (D76, k)]
    MG = [(D20, k), (D34, -k), (D62, -k), (D76, k)]
    DC = [(D48, k), (D34, -k), (D06, -kb)]
    BR = [(D62, k), (D76, -k)]

    ctr(0, [(D06, kb)])                                   # black padding (probe)
    ctr(1, [(D06, k), (D20, -2 * k), (D34, k)])           # band 0.20 (probe)
    ctr(2, [(D20, k), (D34, -2 * k), (D48, k)])           # band 0.34 (probe)
    ctr(3, [(D34, k), (D48, -2 * k), (D62, k)])           # band 0.48 (probe)
    ctr(4, [(D48, k), (D62, -2 * k), (D76, k)])           # band 0.62 (probe)
    ctr(5, BR); b2[5] = 1.0                               # bright (probe)
    ctr(6, [(EHP, 0.5), (EHN, 0.5)])                      # horizontal edges (probe)
    ctr(7, [(EVP, 0.5), (EVN, 0.5)])                      # vertical edges (probe)
    ctr(8, EDG); b2[8] = -0.9                             # strong edges
    nine(9, EDG, -2.0 / 9.0); ctr(9, [(D06, -kb)]); b2[9] = 1.0   # smooth non-black (probe)
    ctr(10, MG); nine(10, EDG, -2.0 / 9.0)                # smooth mid-grey
    ctr(11, EDG, 0.5); ctr(11, DK, 2.0); b2[11] = -2.0    # edges in dark (probe)
    ctr(12, EDG, 0.5); ctr(12, DM, 2.0); b2[12] = -2.0    # edges in mid-dark
    ctr(13, EDG, 0.5); ctr(13, DG, 2.0); b2[13] = -2.0    # edges in grey
    for o in (14, 15, 16, 17):                            # total edge energy x 4 regions
        ctr(o, EDG, 0.25)
    ctr(18, [(LPP, 0.5), (LPN, 0.5)])                     # fine texture (probe)
    ctr(19, EDG, 0.5); ctr(19, BR, 2.0)                   # edges in bright tissue (probe)
    for o in (20, 21, 22, 23):                            # brightness x 4 regions (probe)
        ctr(o, [(D76, -1.0 / (S * 0.76))]); b2[o] = 1.0
    for o in (24, 26, 28, 29):                            # dark non-black x 4 regions (probe)
        ctr(o, DC)
    ctr(25, BR); nine(25, EDG, -2.0 / 9.0); b2[25] = 1.0  # smooth bright
    nine(27, DC, 3.0 / 9.0); b2[27] = -2.0                # solid dark core
    nine(30, EDG, 0.25 / 9.0); b2[30] = -0.05             # edge density (probe)
    ctr(31, [(LPP, 0.3), (LPN, 0.3), (RHP, 0.3), (RHN, 0.3), (RVP, 0.3)])  # any fine structure (probe)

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
    R0 = np.zeros((4, 4)); R0[0, :] = 1.0
    R3 = np.zeros((4, 4)); R3[3, :] = 1.0
    RL = np.zeros((4, 4)); RL[1:3, 0] = 1.0; RL[1:3, 3] = 1.0
    RC = np.zeros((4, 4)); RC[1:3, 1:3] = 1.0

    plan = {
        8: (-0.5, C),
        10: (0.3, L),
        12: (-0.5, L),
        13: (-1.0, L),
        14: (-1.5, R0), 15: (-3.0, RL), 16: (-3.0, RC), 17: (-1.5, R3),
        20: (0.02, R0), 21: (0.02, RL), 22: (0.02, RC), 23: (0.02, R3),
        24: (-0.02, R0), 26: (-0.02, RL), 28: (-0.02, RC), 29: (-0.02, R3),
        25: (0.5, C),
        27: (-0.6, I),
    }
    fcw = np.zeros((32, 4, 4))
    for ch, (a, M) in plan.items():
        fcw[ch] = a * M
    fc_w = fcw.reshape(1, 512)          # index = channel*16 + row*4 + col
    fc_b = np.array([6.5])

    return {
        "conv1.weight": w1.astype(np.float32),
        "conv1.bias": b1.astype(np.float32),
        "conv2.weight": w2.astype(np.float32),
        "conv2.bias": b2.astype(np.float32),
        "fc.weight": fc_w.astype(np.float32),
        "fc.bias": fc_b.astype(np.float32),
    }
