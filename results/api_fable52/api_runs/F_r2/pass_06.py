# weights_diag_v6.py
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
        # 'L': dark on the left, brighter on the right; 'R': mirror image;
        # 'U': dark above, brighter below
        for ch, v in terms:
            for j in range(3):
                if side == 'L':
                    w2[o, ch, j, 0] += scale * v / 3.0; w2[o, ch, j, 2] -= scale * v / 3.0
                elif side == 'R':
                    w2[o, ch, j, 2] += scale * v / 3.0; w2[o, ch, j, 0] -= scale * v / 3.0
                else:
                    w2[o, ch, 0, j] += scale * v / 3.0; w2[o, ch, 2, j] -= scale * v / 3.0

    LED = [(LHP, 1.0), (LHN, 1.0), (LVP, 1.0), (LVN, 1.0)]   # threshold 0.08
    MED = [(MHP, 1.0), (MHN, 1.0), (MVP, 1.0), (MVN, 1.0)]   # threshold 0.14
    EDG = [(EHP, 1.0), (EHN, 1.0), (EVP, 1.0), (EVN, 1.0)]   # threshold 0.24
    NEG = lambda terms: [(ch, -v) for ch, v in terms]
    CAP = LED + NEG(EDG)                      # capped edges, band 0.08-0.24 (sum max 0.64)
    DWR = [(D62, k / 2.0), (D34, -k / 2.0), (D06, -kb)]   # dark ramp 0.34-0.62, zero on black
    SM = -2.0 / (0.4 * 9.0)                   # smoothness penalty per neighbour

    for o in range(0, 4):                                 # black padding x 4 regions (probes)
        ctr(o, [(D06, kb)])
    for o in range(4, 12):                                # capped edges x 8 regions
        ctr(o, CAP, 2.0)
    border(12, DWR, 'L'); b2[12] = -0.3                   # right lung -> mediastinum (col 1)
    border(13, DWR, 'L'); b2[13] = -0.3                   # left lung -> chest wall (col 3)
    border(14, DWR, 'R'); b2[14] = -0.3                   # heart -> left lung (col 2)
    border(15, DWR, 'R'); b2[15] = -0.3                   # chest wall -> right lung (col 0)
    for o in range(16, 21):                               # smooth and not dark x 5 regions
        ctr(o, [(D62, -k / 2.0), (D34, k / 2.0)]); nine(o, CAP, SM); b2[o] = 1.0
    ctr(21, LED + NEG(MED), 5.0)                          # capped band 0.08-0.14 (probe)
    ctr(22, MED + NEG(EDG), 3.0)                          # capped band 0.14-0.24 (probe)
    for o in (23, 24):                                    # structured AND dark (probes)
        ctr(o, CAP, 1.5); ctr(o, DWR); b2[o] = -0.9
    for o in (25, 26):                                    # smooth dark non-black (probes)
        ctr(o, DWR); nine(o, CAP, SM)
    for o in (27, 28):                                    # smooth non-black, any brightness (probes)
        ctr(o, [(D06, -kb)]); nine(o, CAP, SM); b2[o] = 1.0
    border(29, DWR, 'U'); b2[29] = -0.3                   # diaphragm border, read in row 2 (probe)
    border(30, DWR, 'U'); b2[30] = -0.3                   # diaphragm border, read in row 3 (probe)
    ctr(31, LED, 0.25)                                    # amplitude edges, reference (probe)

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
    ROW2 = RD + RF
    COL = [cells([(1, c), (2, c)]) for c in range(4)]     # lung rows of each column

    cap_w = [-0.7, -0.4, -0.05, -0.5, -2.2, -2.6, -0.3, -0.3]

    fcw = np.zeros((32, 4, 4))
    fcw[0] = -0.04 * R0          # black padding probes (sign against the artefact)
    fcw[1] = -0.04 * RLAT
    fcw[2] = -0.04 * RCEN
    fcw[3] = -0.04 * R3
    for i in range(8):
        fcw[4 + i] = cap_w[i] * REG[i]
    fcw[12] = -8.0 * COL[1]      # right lung -> mediastinum
    fcw[13] = -1.0 * COL[3]      # left lung -> chest wall
    fcw[14] = -8.0 * COL[2]      # heart -> left lung
    fcw[15] = -1.0 * COL[0]      # chest wall -> right lung
    fcw[16] = 2.0 * RE           # smooth and not dark: upper central
    fcw[17] = 2.0 * RF           # lower central
    fcw[18] = 1.0 * RLAT         # lateral lung cells
    fcw[19] = 0.02 * R0          # probe
    fcw[20] = 0.02 * R3          # probe
    fcw[23] = -0.1 * RCEN        # structured AND dark (probes)
    fcw[24] = -0.1 * RLAT
    fcw[25] = 0.1 * RCEN         # smooth dark non-black (probes)
    fcw[26] = 0.1 * RLAT
    fcw[27] = 0.1 * RCEN         # smooth non-black (probes)
    fcw[28] = 0.1 * RLAT
    fcw[29] = -0.1 * ROW2        # diaphragm border (probes)
    fcw[30] = -0.1 * R3

    gscale = 0.75
    fc_w = (gscale * fcw).reshape(1, 512)     # index = channel*16 + row*4 + col
    fc_b = np.array([7.2])

    return {
        "conv1.weight": w1.astype(np.float32),
        "conv1.bias": b1.astype(np.float32),
        "conv2.weight": w2.astype(np.float32),
        "conv2.bias": b2.astype(np.float32),
        "fc.weight": fc_w.astype(np.float32),
        "fc.bias": fc_b.astype(np.float32),
    }
