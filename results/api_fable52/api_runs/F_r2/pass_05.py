# weights_diag_v5.py
import numpy as np
import math


def make_weights():
    # ---------------- conv1 ----------------
    S = 4.0
    T = [0.06, 0.34, 0.48, 0.62]
    g1 = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
    d1 = np.array([-1.0, -2.0, 0.0, 2.0, 1.0]) / 3.0
    G = np.outer(g1, g1)
    KH = np.outer(d1, g1)       # + when bright below
    KV = np.outer(g1, d1)       # + when bright to the right

    w1 = np.zeros((16, 1, 5, 5))
    b1 = np.zeros(16)
    for i, t in enumerate(T):                 # 0..3 darker-than ladder
        w1[i, 0] = -S * G
        b1[i] = S * t
    kernels = [KH, -KH, KV, -KV]              # H+, H-, V+, V-
    for j, thr in enumerate([0.02, 0.08, 0.24]):   # 4..7, 8..11, 12..15
        for d in range(4):
            c = 4 + 4 * j + d
            w1[c, 0] = 6.0 * kernels[d]
            b1[c] = -thr

    # ---------------- conv2 ----------------
    (D06, D34, D48, D62,
     ZHP, ZHN, ZVP, ZVN,
     LHP, LHN, LVP, LVN,
     EHP, EHN, EVP, EVN) = range(16)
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

    def border(o, terms, side, scale=1.0):
        # 'L': dark on the left, brighter on the right; 'R': mirror image
        for ch, v in terms:
            for j in range(3):
                if side == 'L':
                    w2[o, ch, j, 0] += scale * v / 3.0; w2[o, ch, j, 2] -= scale * v / 3.0
                else:
                    w2[o, ch, j, 2] += scale * v / 3.0; w2[o, ch, j, 0] -= scale * v / 3.0

    ZED = [(ZHP, 1.0), (ZHN, 1.0), (ZVP, 1.0), (ZVN, 1.0)]
    LED = [(LHP, 1.0), (LHN, 1.0), (LVP, 1.0), (LVN, 1.0)]
    EDG = [(EHP, 1.0), (EHN, 1.0), (EVP, 1.0), (EVN, 1.0)]
    NEG = lambda terms: [(ch, -v) for ch, v in terms]
    CAP = LED + NEG(EDG)                      # capped edges, band 0.08-0.24 (sum max 0.64)
    DC = [(D48, k), (D34, -k), (D06, -kb)]                # dark ramp 0.34-0.48, zero on black
    DWR = [(D62, k / 2.0), (D34, -k / 2.0), (D06, -kb)]   # dark ramp 0.34-0.62, zero on black
    SM = -2.0 / (0.4 * 9.0)                   # smoothness penalty per neighbour

    ctr(0, [(D06, kb)])                                   # black padding (probe, weight 0)
    for o in range(1, 9):                                 # capped edges x 8 regions
        ctr(o, CAP, 2.0)
    for o in (9, 10, 13, 14):                             # wide-ramp border, lung on the left
        border(o, DWR, 'L'); b2[o] = -0.3
    for o in (11, 12, 15, 16):                            # wide-ramp border, lung on the right
        border(o, DWR, 'R'); b2[o] = -0.3
    ctr(17, ZED + NEG(LED), 4.0)                          # capped band 0.02-0.08 (probe)
    ctr(18, ZED + NEG(EDG), 1.2)                          # capped band 0.02-0.24 (probe)
    ctr(19, LED, 0.25)                                    # amplitude edges, pass-4 reference (probe)
    ctr(20, [(LVP, 4.0), (LVN, 4.0), (EVP, -4.0), (EVN, -4.0)])   # capped vertical (probe)
    ctr(21, [(LHP, 4.0), (LHN, 4.0), (EHP, -4.0), (EHN, -4.0)])   # capped horizontal (probe)
    border(22, DC, 'L'); b2[22] = -0.3                    # pass-4 borders, reference (probes)
    border(23, DC, 'R'); b2[23] = -0.3
    ctr(24, [(D06, -kb)]); nine(24, CAP, SM); b2[24] = 1.0          # smooth non-black (probe)
    for o in (25, 26, 27, 28):                            # smooth and not dark x 4 regions (probes)
        ctr(o, [(D62, -k / 2.0), (D34, k / 2.0)]); nine(o, CAP, SM); b2[o] = 1.0
    ctr(29, [(D34, k), (D48, -2.0 * k), (D62, k)]); nine(29, CAP, SM)   # smooth grey (probe)
    ctr(30, DWR); nine(30, CAP, SM)                       # smooth dark non-black (probe)
    nine(31, CAP, 2.0 / 9.0); b2[31] = -0.3               # densely structured area (probe)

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
    COL = [cells([(1, c), (2, c)]) for c in range(4)]     # lung rows of each column

    cap_w = [-0.7, -0.4, -0.3, -1.0, -2.2, -2.2, -0.3, -0.3]

    fcw = np.zeros((32, 4, 4))
    for i in range(8):
        fcw[1 + i] = cap_w[i] * REG[i]
    fcw[9] = -6.0 * COL[1]       # right lung -> mediastinum
    fcw[10] = -1.5 * COL[3]      # left lung -> chest wall
    fcw[11] = -6.0 * COL[2]      # heart -> left lung
    fcw[12] = -1.5 * COL[0]      # chest wall -> right lung
    fcw[13] = -0.02 * COL[0]     # opposite pairings (probes)
    fcw[14] = -0.02 * COL[2]
    fcw[15] = -0.02 * COL[1]
    fcw[16] = -0.02 * COL[3]
    fcw[25] = 0.02 * R0          # smooth and not dark (probes)
    fcw[26] = 0.02 * RLAT
    fcw[27] = 0.02 * RCEN
    fcw[28] = 0.02 * R3

    gscale = 0.75
    fc_w = (gscale * fcw).reshape(1, 512)     # index = channel*16 + row*4 + col
    fc_b = np.array([7.3])

    return {
        "conv1.weight": w1.astype(np.float32),
        "conv1.bias": b1.astype(np.float32),
        "conv2.weight": w2.astype(np.float32),
        "conv2.bias": b2.astype(np.float32),
        "fc.weight": fc_w.astype(np.float32),
        "fc.bias": fc_b.astype(np.float32),
    }
