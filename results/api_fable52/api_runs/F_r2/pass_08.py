# weights_diag_v8.py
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
    for j, thr in enumerate([0.08, 0.24, 0.40]):   # 4..7, 8..11, 12..15
        for d in range(4):
            c = 4 + 4 * j + d
            w1[c, 0] = 6.0 * kernels[d]
            b1[c] = -thr

    # ---------------- conv2 ----------------
    (D06, D34, D48, D62,
     LHP, LHN, LVP, LVN,
     EHP, EHN, EVP, EVN,
     VHP, VHN, VVP, VVN) = range(16)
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
    EDG = [(EHP, 1.0), (EHN, 1.0), (EVP, 1.0), (EVN, 1.0)]   # threshold 0.24
    VED = [(VHP, 1.0), (VHN, 1.0), (VVP, 1.0), (VVN, 1.0)]   # threshold 0.40
    NEG = lambda terms: [(ch, -v) for ch, v in terms]
    CAP = LED + NEG(EDG)                      # capped edges, band 0.08-0.24
    CAP2 = EDG + NEG(VED)                     # capped edges, band 0.24-0.40
    DWR = [(D62, k / 2.0), (D34, -k / 2.0), (D06, -kb)]   # dark ramp 0.34-0.62, zero on black
    NOTDARK = [(D62, -k / 2.0), (D34, k / 2.0)]           # +1 -> 0 below 0.34, 1 above 0.62
    MIDGREY = [(D34, k), (D48, -2.0 * k), (D62, k)]       # tent: 0 at 0.34, 1 at 0.48, 0 at 0.62
    SM = -2.0 / (0.4 * 9.0)                   # smoothness penalty per neighbour

    ctr(0, [(D06, kb)])                                   # black padding (probe, weight 0)
    for o in (1, 2, 3, 4):                                # capped edges, one per central cell
        ctr(o, CAP, 2.0)
    for o in (5, 6):                                      # strong-edge amplitude, upper / lower central
        ctr(o, EDG, 0.25)
    border(7, DWR, 'L'); b2[7] = -0.3                     # right lung -> mediastinum, row 1
    border(8, DWR, 'L'); b2[8] = -0.3                     # right lung -> mediastinum, row 2
    border(9, DWR, 'R'); b2[9] = -0.3                     # heart -> left lung, row 1
    border(10, DWR, 'R'); b2[10] = -0.3                   # heart -> left lung, row 2
    for o in (11, 12):                                    # smooth and not dark, upper / lower central
        ctr(o, NOTDARK); nine(o, CAP, SM); b2[o] = 1.0
    for o in (13, 14, 24):                                # strict smooth and not dark (24: lateral probe)
        ctr(o, NOTDARK); nine(o, CAP, SM * 2.0); b2[o] = 1.0
    for o in (15, 16):                                    # capped band 0.24-0.40 (probes)
        ctr(o, CAP2, 2.0)
    ctr(17, LED, 0.25)                                    # amplitude edges, whole-image reference (probe)
    border(18, DWR, 'L'); b2[18] = -0.5                   # borders with dead zone 0.5 (probes)
    border(19, DWR, 'R'); b2[19] = -0.5
    ctr(20, NOTDARK); nine(20, CAP, SM * 4.0); b2[20] = 1.0   # very strict smooth (probe)
    ctr(21, [(EHP, 0.5), (EHN, 0.5)])                     # strong horizontal edges (probe)
    ctr(22, [(EVP, 0.5), (EVN, 0.5)])                     # strong vertical edges (probe)
    ctr(23, EDG, 0.25)                                    # strong edges, lateral (probe)
    ctr(25, LED, 2.0); ctr(25, EDG, -4.0); ctr(25, VED, 2.0)  # moderate-only edges, tent at 0.24 (probe)
    ctr(26, CAP, 1.5); ctr(26, DWR); b2[26] = -0.9        # structured AND dark (probe)
    ctr(27, MIDGREY)                                      # mid-grey area (probe)
    ctr(28, DWR)                                          # dark non-black area (probe)
    nine(29, DWR, 3.0 / 9.0); b2[29] = -2.0               # solid dark core (probe)
    ctr(30, VED, 0.25)                                    # very strong edge amplitude (probe)
    ctr(31, MIDGREY); ctr(31, EDG, -2.0)                  # mid-grey without strong edges (probe)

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

    fcw = np.zeros((32, 4, 4))
    fcw[1] = -1.2 * C11          # capped edges
    fcw[2] = -1.2 * C12
    fcw[3] = -2.2 * C21
    fcw[4] = -2.2 * C22
    fcw[5] = -4.0 * RE           # strong-edge amplitude
    fcw[6] = -4.0 * RF
    fcw[7] = -10.0 * C11         # right lung -> mediastinum
    fcw[8] = -10.0 * C21
    fcw[9] = -10.0 * C12         # heart -> left lung
    fcw[10] = -10.0 * C22
    fcw[11] = 1.5 * RE           # smooth and not dark
    fcw[12] = 1.5 * RF
    fcw[13] = 2.0 * RE           # strict smooth and not dark
    fcw[14] = 2.0 * RF
    fcw[15] = -0.05 * RE         # probes from here on
    fcw[16] = -0.05 * RF
    fcw[18] = -0.05 * (C11 + C21)
    fcw[19] = -0.05 * (C12 + C22)
    fcw[20] = 0.05 * RCEN
    fcw[21] = -0.05 * RCEN
    fcw[22] = -0.05 * RCEN
    fcw[23] = -0.05 * RLAT
    fcw[24] = 0.05 * RLAT
    fcw[25] = 0.05 * RCEN
    fcw[26] = -0.05 * RCEN
    fcw[27] = 0.05 * RCEN
    fcw[28] = -0.05 * RCEN
    fcw[29] = -0.05 * RCEN
    fcw[30] = -0.05 * RCEN
    fcw[31] = 0.05 * RCEN

    gscale = 0.75
    fc_w = (gscale * fcw).reshape(1, 512)     # index = channel*16 + row*4 + col
    fc_b = np.array([5.8])

    return {
        "conv1.weight": w1.astype(np.float32),
        "conv1.bias": b1.astype(np.float32),
        "conv2.weight": w2.astype(np.float32),
        "conv2.bias": b2.astype(np.float32),
        "fc.weight": fc_w.astype(np.float32),
        "fc.bias": fc_b.astype(np.float32),
    }
