# weights_diag_v11.py
import numpy as np
import math


def make_weights():
    # ---------------- conv1 (unchanged since v8) ----------------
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
    BLACK = [(D06, kb)]                       # 1 on black padding
    DWR = [(D62, k / 2.0), (D34, -k / 2.0), (D06, -kb)]   # dark ramp 0.34-0.62, zero on black
    NOTDARK = [(D62, -k / 2.0), (D34, k / 2.0)]           # +1 -> 0 below 0.34, 1 above 0.62
    SM = -2.0 / (0.4 * 9.0)                   # smoothness penalty per neighbour

    ctr(0, BLACK)                                         # black padding (probe, weight 0)
    for o in (1, 2, 3, 4):                                # capped 0.08-0.24, one per central cell
        ctr(o, CAP, 2.0)
    for o in (5, 6):                                      # capped 0.24-0.40, upper / lower central
        ctr(o, CAP2, 2.0)
    border(7, DWR, 'L'); b2[7] = -0.3                     # right lung -> mediastinum, row 1
    border(8, DWR, 'L'); b2[8] = -0.3                     # right lung -> mediastinum, row 2
    border(9, DWR, 'R'); b2[9] = -0.3                     # heart -> left lung, row 1
    border(10, DWR, 'R'); b2[10] = -0.3                   # heart -> left lung, row 2
    for o in (11, 12, 27, 28):                            # smooth and not dark (27, 28: column probes)
        ctr(o, NOTDARK); nine(o, CAP, SM); b2[o] = 1.0
    for o in (13, 14):                                    # strict smooth and not dark
        ctr(o, NOTDARK); nine(o, CAP, SM * 2.0); b2[o] = 1.0
    for o in (15, 16):                                    # rib pair: upper edge above, lower edge 4 px below (probes)
        w2[o, LHP, 0, 1] += 4.0; w2[o, EHP, 0, 1] -= 4.0
        w2[o, LHN, 1, 1] += 4.0; w2[o, EHN, 1, 1] -= 4.0
        b2[o] = -0.64
    for o in (17, 18):                                    # intercostal gap: lower rib edge, next upper edge 8 px below (probes)
        w2[o, LHN, 0, 1] += 4.0; w2[o, EHN, 0, 1] -= 4.0
        w2[o, LHP, 2, 1] += 4.0; w2[o, EHP, 2, 1] -= 4.0
        b2[o] = -0.64
    ctr(19, [(EVP, 0.5)])                                 # sharp dark->bright edge, read in column 1 (probe)
    ctr(20, [(EVN, 0.5)])                                 # sharp bright->dark edge, read in column 2 (probe)
    ctr(21, [(EVN, 0.5)])                                 # control: opposite polarity in column 1 (probe)
    ctr(22, [(EVP, 0.5)])                                 # control: opposite polarity in column 2 (probe)
    ctr(23, EDG, 0.25)                                    # strong-edge amplitude, the pass-8 feature (probe)
    ctr(24, CAP2, 2.0); ctr(24, BLACK, 0.4)               # bar-neutral edge band, lower lateral (probe)
    ctr(25, CAP2, 2.0); ctr(25, BLACK, 0.4)               # bar-neutral edge band, whole-image reference (probe)
    ctr(26, LED, 0.25)                                    # amplitude edges, cross-pass reference (probe)
    for o in (29, 30):                                    # capped 0.24-0.40 by column (probes)
        ctr(o, CAP2, 2.0)
    # channel 31 is unused in this pass (all zeros)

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
    COL1 = C11 + C21
    COL2 = C12 + C22
    RLATL = cells([(2, 0), (2, 3)])  # lower lateral lung

    fcw = np.zeros((32, 4, 4))
    fcw[1] = -1.2 * C11          # capped 0.08-0.24
    fcw[2] = -1.2 * C12
    fcw[3] = -2.2 * C21
    fcw[4] = -2.2 * C22
    fcw[5] = -1.6 * RE           # capped 0.24-0.40
    fcw[6] = -1.6 * RF
    fcw[7] = -10.0 * C11         # right lung -> mediastinum
    fcw[8] = -10.0 * C21
    fcw[9] = -10.0 * C12         # heart -> left lung
    fcw[10] = -10.0 * C22
    fcw[11] = 1.5 * RE           # smooth and not dark
    fcw[12] = 1.5 * RF
    fcw[13] = 2.0 * RE           # strict smooth and not dark
    fcw[14] = 2.0 * RF
    fcw[15] = -0.02 * RE         # probes from here on
    fcw[16] = -0.02 * RF
    fcw[17] = -0.02 * RE
    fcw[18] = -0.02 * RF
    fcw[19] = -0.02 * COL1
    fcw[20] = -0.02 * COL2
    fcw[21] = -0.02 * COL1
    fcw[22] = -0.02 * COL2
    fcw[23] = -0.02 * RCEN
    fcw[24] = -0.02 * RLATL
    fcw[27] = 0.02 * COL1
    fcw[28] = 0.02 * COL2
    fcw[29] = -0.02 * COL1
    fcw[30] = -0.02 * COL2

    gscale = 0.75
    fc_w = (gscale * fcw).reshape(1, 512)     # index = channel*16 + row*4 + col
    fc_b = np.array([6.5])

    return {
        "conv1.weight": w1.astype(np.float32),
        "conv1.bias": b1.astype(np.float32),
        "conv2.weight": w2.astype(np.float32),
        "conv2.bias": b2.astype(np.float32),
        "fc.weight": fc_w.astype(np.float32),
        "fc.bias": fc_b.astype(np.float32),
    }
