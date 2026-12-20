# weights_diag_v7.py
import numpy as np
import math


def make_weights():
    # ---------------- conv1 (unchanged from v6) ----------------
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
    for j, thr in enumerate([0.08, 0.14, 0.24]):   # 4..7, 8..11, 12..15
        for d in range(4):
            c = 4 + 4 * j + d
            w1[c, 0] = 6.0 * kernels[d]
            b1[c] = -thr

    # ---------------- conv2 ----------------
    (D06, D34, D48, D62,
     LHP, LHN, LVP, LVN,
     MHP, MHN, MVP, MVN,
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

    LED = [(LHP, 1.0), (LHN, 1.0), (LVP, 1.0), (LVN, 1.0)]   # threshold 0.08
    MED = [(MHP, 1.0), (MHN, 1.0), (MVP, 1.0), (MVN, 1.0)]   # threshold 0.14
    EDG = [(EHP, 1.0), (EHN, 1.0), (EVP, 1.0), (EVN, 1.0)]   # threshold 0.24
    NEG = lambda terms: [(ch, -v) for ch, v in terms]
    CAP = LED + NEG(EDG)                      # capped edges, band 0.08-0.24
    DWR = [(D62, k / 2.0), (D34, -k / 2.0), (D06, -kb)]   # dark ramp 0.34-0.62, zero on black
    NOTDARK = [(D62, -k / 2.0), (D34, k / 2.0)]           # +1 -> 0 below 0.34, 1 above 0.62
    BRIGHT = [(D62, -k), (D48, k)]                        # +1 -> 0 below 0.48, 1 above 0.62
    MIDGREY = [(D34, k), (D48, -2.0 * k), (D62, k)]       # tent: 0 at 0.34, 1 at 0.48, 0 at 0.62
    SM = -2.0 / (0.4 * 9.0)                   # smoothness penalty per neighbour

    ctr(0, [(D06, kb)])                                   # black padding (probe, weight 0)
    for o in range(1, 8):                                 # capped edges: 4 central cells + 3 probes
        ctr(o, CAP, 2.0)
    border(8, DWR, 'L'); b2[8] = -0.3                     # right lung -> mediastinum, row 1
    border(9, DWR, 'L'); b2[9] = -0.3                     # right lung -> mediastinum, row 2
    border(10, DWR, 'R'); b2[10] = -0.3                   # heart -> left lung, row 1
    border(11, DWR, 'R'); b2[11] = -0.3                   # heart -> left lung, row 2
    for o in range(12, 17):                               # smooth and not dark: 4 central cells + lateral
        ctr(o, NOTDARK); nine(o, CAP, SM); b2[o] = 1.0
    for o in (17, 18):                                    # smooth and bright (probes)
        ctr(o, BRIGHT); nine(o, CAP, SM); b2[o] = 1.0
    for o in (19, 20):                                    # smooth and mid-grey (probes)
        ctr(o, MIDGREY); nine(o, CAP, SM)
    for o in (21, 22):                                    # dark non-black area (probes)
        ctr(o, DWR)
    nine(23, DWR, 3.0 / 9.0); b2[23] = -2.0               # solid dark core (probe)
    ctr(24, NOTDARK); nine(24, CAP, SM / 2.0); b2[24] = 1.0   # looser smoothness (probe)
    ctr(25, NOTDARK); nine(25, CAP, SM * 2.0); b2[25] = 1.0   # stricter smoothness (probe)
    ctr(26, MED + NEG(EDG), 3.0)                          # capped band 0.14-0.24 (probe)
    ctr(27, LED, 0.25)                                    # amplitude edges, reference (probe)
    ctr(28, [(LVP, 4.0), (LVN, 4.0), (EVP, -4.0), (EVN, -4.0)])   # capped vertical (probe)
    ctr(29, [(LHP, 4.0), (LHN, 4.0), (EHP, -4.0), (EHN, -4.0)])   # capped horizontal (probe)
    ctr(30, EDG, 0.25)                                    # strong edges (probe)
    border(31, DWR, 'L'); b2[31] = -0.1                   # border with small dead zone (probe)

    # ---------------- fc ----------------
    def cells(lst):
        M = np.zeros((4, 4))
        for r, c in lst:
            M[r, c] = 1.0
        return M

    C11 = cells([(1, 1)])            # upper right lung
    C12 = cells([(1, 2)])            # upper mediastinum / left lung
    C21 = cells([(2, 1)])            # lower right lung
    C22 = cells([(2, 2)])            # heart / lower left lung
    RE = C11 + C12                   # upper central
    RF = C21 + C22                   # lower central
    RCEN = RE + RF
    RLAT = cells([(1, 0), (1, 3), (2, 0), (2, 3)])
    R0 = cells([(0, 0), (0, 1), (0, 2), (0, 3)])
    R3 = cells([(3, 0), (3, 1), (3, 2), (3, 3)])

    fcw = np.zeros((32, 4, 4))
    fcw[1] = -1.8 * C11          # capped edges, central cells
    fcw[2] = -1.8 * C12
    fcw[3] = -2.6 * C21
    fcw[4] = -2.6 * C22
    fcw[5] = -0.05 * RLAT        # probes
    fcw[6] = -0.05 * R0
    fcw[7] = -0.05 * R3
    fcw[8] = -8.0 * C11          # right lung -> mediastinum
    fcw[9] = -8.0 * C21
    fcw[10] = -8.0 * C12         # heart -> left lung
    fcw[11] = -8.0 * C22
    fcw[12] = 2.0 * C11          # smooth and not dark, central cells
    fcw[13] = 2.0 * C12
    fcw[14] = 2.0 * C21
    fcw[15] = 2.0 * C22
    fcw[16] = 1.0 * RLAT
    fcw[17] = 0.05 * RE          # probes from here on
    fcw[18] = 0.05 * RF
    fcw[19] = 0.05 * RE
    fcw[20] = 0.05 * RF
    fcw[21] = -0.05 * RE
    fcw[22] = -0.05 * RF
    fcw[23] = -0.05 * RCEN
    fcw[24] = 0.05 * RCEN
    fcw[25] = 0.05 * RCEN
    fcw[26] = -0.05 * RCEN
    fcw[28] = -0.05 * RCEN
    fcw[29] = -0.05 * RCEN
    fcw[30] = -0.05 * RCEN
    fcw[31] = -0.05 * (C11 + C21)

    gscale = 0.75
    fc_w = (gscale * fcw).reshape(1, 512)     # index = channel*16 + row*4 + col
    fc_b = np.array([4.7])

    return {
        "conv1.weight": w1.astype(np.float32),
        "conv1.bias": b1.astype(np.float32),
        "conv2.weight": w2.astype(np.float32),
        "conv2.bias": b2.astype(np.float32),
        "fc.weight": fc_w.astype(np.float32),
        "fc.bias": fc_b.astype(np.float32),
    }
