# weights_diag_v3.py
import numpy as np
import math


def make_weights():
    # ---------------- conv1 ----------------
    S = 4.0
    T = [0.06, 0.20, 0.34, 0.48, 0.62, 0.76]
    g1 = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
    d1 = np.array([-1.0, -2.0, 0.0, 2.0, 1.0]) / 3.0
    G = np.outer(g1, g1)
    KH = np.outer(d1, g1)       # + when bright below
    KV = np.outer(g1, d1)       # + when bright to the right
    LAP = np.zeros((5, 5))
    LAP[1:4, 1:4] = -1.0 / 8.0
    LAP[2, 2] = 1.0

    w1 = np.zeros((16, 1, 5, 5))
    b1 = np.zeros(16)
    for i, t in enumerate(T):                 # 0..5 darker-than ladder
        w1[i, 0] = -S * G
        b1[i] = S * t
    w1[6, 0] = 6.0 * KH;   b1[6] = -0.24      # edges, threshold step 0.04
    w1[7, 0] = -6.0 * KH;  b1[7] = -0.24
    w1[8, 0] = 6.0 * KV;   b1[8] = -0.24
    w1[9, 0] = -6.0 * KV;  b1[9] = -0.24
    w1[10, 0] = 6.0 * KH;  b1[10] = -0.08     # low-threshold edges (probe)
    w1[11, 0] = -6.0 * KH; b1[11] = -0.08
    w1[12, 0] = 6.0 * KV;  b1[12] = -0.08
    w1[13, 0] = -6.0 * KV; b1[13] = -0.08
    w1[14, 0] = 10.0 * LAP;  b1[14] = -0.20   # fine bright detail
    w1[15, 0] = -10.0 * LAP; b1[15] = -0.20   # fine dark detail

    # ---------------- conv2 ----------------
    (D06, D20, D34, D48, D62, D76, EHP, EHN, EVP, EVN,
     LHP, LHN, LVP, LVN, LPP, LPN) = range(16)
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
    LED = [(LHP, 1.0), (LHN, 1.0), (LVP, 1.0), (LVN, 1.0)]
    MG = [(D20, k), (D34, -k), (D62, -k), (D76, k)]   # flat on [.34,.62]
    DC = [(D48, k), (D34, -k), (D06, -kb)]            # dark non-black
    DK2 = [(D34, k), (D20, -k), (D06, -kb)]           # very dark non-black
    BR = [(D62, k), (D76, -k)]                        # +1 -> bright ramp

    ctr(0, [(D06, kb)])                                   # black padding (probe)
    for o in range(1, 9):                                 # total edges x 8 regions
        ctr(o, EDG, 0.25)
    for o in range(9, 17):                                # dark non-black x 8 regions
        ctr(o, DC)
    for o in range(17, 21):                               # solid dark core x 4 regions
        nine(o, DC, 3.0 / 9.0); b2[o] = -2.0
    for ch, v in DC:                                      # coarse lung borders
        for j in range(3):
            w2[21, ch, j, 0] += v / 3.0; w2[21, ch, j, 2] -= v / 3.0   # dark left, bright right
            w2[22, ch, j, 2] += v / 3.0; w2[22, ch, j, 0] -= v / 3.0   # dark right, bright left
    b2[21] = b2[22] = -0.3
    ctr(23, MG); nine(23, EDG, -2.0 / 9.0)                # smooth mid-grey
    ctr(24, BR); nine(24, EDG, -2.0 / 9.0); b2[24] = 1.0  # smooth bright
    ctr(25, LED, 0.25)                                    # low-threshold edges (probe)
    ctr(26, [(LHP, 0.5), (LHN, 0.5)])                     # low-threshold horizontal (probe)
    ctr(27, [(LPP, 0.5), (LPN, 0.5)])                     # Laplacian texture (probe)
    for ch, v in DC:                                      # coarse spots (probes)
        w2[28, ch, :, :] -= v / 8.0; w2[28, ch, 1, 1] += v + v / 8.0   # dark spot
        w2[29, ch, :, :] += v / 8.0; w2[29, ch, 1, 1] -= v + v / 8.0   # bright spot in dark
    b2[28] = b2[29] = -0.3
    ctr(30, DK2)                                          # very dark non-black (probe)
    ctr(31, [(D48, -k), (D34, k)]); nine(31, EDG, -2.0 / 9.0); b2[31] = 1.0  # smooth non-dark (probe)

    # ---------------- fc ----------------
    def cells(lst):
        M = np.zeros((4, 4))
        for r, c in lst:
            M[r, c] = 1.0
        return M

    RA = cells([(0, 1), (0, 2)])     # row 0 middle
    RB = cells([(0, 0), (0, 3)])     # row 0 corners
    RC = cells([(1, 0), (1, 3)])     # upper lateral lung
    RD = cells([(2, 0), (2, 3)])     # lower lateral lung
    RE = cells([(1, 1), (1, 2)])     # upper central lung
    RF = cells([(2, 1), (2, 2)])     # lower central lung
    RG = cells([(3, 1), (3, 2)])     # row 3 middle
    RH = cells([(3, 0), (3, 3)])     # row 3 corners
    REG = [RA, RB, RC, RD, RE, RF, RG, RH]
    R0 = RA + RB
    R3 = RG + RH
    RLAT = RC + RD
    RCEN = RE + RF
    L = np.array([[0.2, 0.5, 0.5, 0.2],
                  [0.7, 1.0, 1.0, 0.7],
                  [0.7, 1.0, 1.0, 0.7],
                  [0.3, 0.4, 0.4, 0.3]])
    C = np.array([[0.0, 0.0, 0.0, 0.0],
                  [0.6, 1.0, 1.0, 0.6],
                  [0.6, 1.0, 1.0, 0.6],
                  [0.0, 0.0, 0.0, 0.0]])

    edge_w = [-1.5, -1.5, -1.5, -1.5, -5.0, -5.0, -1.0, -1.0]
    dc_w = [-0.02, -0.02, 0.02, 0.02, -1.0, -1.0, -0.02, -0.02]

    fcw = np.zeros((32, 4, 4))
    for i in range(8):
        fcw[1 + i] = edge_w[i] * REG[i]
        fcw[9 + i] = dc_w[i] * REG[i]
    fcw[17] = -1.5 * RCEN
    fcw[18] = 0.02 * RLAT
    fcw[19] = -0.02 * R0
    fcw[20] = -0.02 * R3
    fcw[21] = -2.0 * C
    fcw[22] = -2.0 * C
    fcw[23] = 0.5 * L
    fcw[24] = 0.8 * C

    gscale = 0.75
    fc_w = (gscale * fcw).reshape(1, 512)   # index = channel*16 + row*4 + col
    fc_b = np.array([6.0])

    return {
        "conv1.weight": w1.astype(np.float32),
        "conv1.bias": b1.astype(np.float32),
        "conv2.weight": w2.astype(np.float32),
        "conv2.bias": b2.astype(np.float32),
        "fc.weight": fc_w.astype(np.float32),
        "fc.bias": fc_b.astype(np.float32),
    }
