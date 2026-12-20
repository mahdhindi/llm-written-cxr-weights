# weights_diag_v4.py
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

    w1 = np.zeros((16, 1, 5, 5))
    b1 = np.zeros(16)
    for i, t in enumerate(T):                 # 0..5 darker-than ladder
        w1[i, 0] = -S * G
        b1[i] = S * t
    w1[6, 0] = 6.0 * KH;   b1[6] = -0.24      # edges, step threshold 0.04
    w1[7, 0] = -6.0 * KH;  b1[7] = -0.24
    w1[8, 0] = 6.0 * KV;   b1[8] = -0.24
    w1[9, 0] = -6.0 * KV;  b1[9] = -0.24
    w1[10, 0] = 6.0 * KH;  b1[10] = -0.08     # low-threshold edges, step 0.013
    w1[11, 0] = -6.0 * KH; b1[11] = -0.08
    w1[12, 0] = 6.0 * KV;  b1[12] = -0.08
    w1[13, 0] = -6.0 * KV; b1[13] = -0.08
    w1[14, 0] = 6.0 * KH;  b1[14] = -0.02     # near-zero-threshold horizontal edges (probe)
    w1[15, 0] = -6.0 * KH; b1[15] = -0.02

    # ---------------- conv2 ----------------
    (D06, D20, D34, D48, D62, D76, EHP, EHN, EVP, EVN,
     LHP, LHN, LVP, LVN, ZHP, ZHN) = range(16)
    k = 1.0 / (S * 0.14)
    kb = 1.0 / (S * 0.06)
    w2 = np.zeros((32, 16, 3, 3))
    b2 = np.zeros(32)

    def ctr(o, terms, scale=1.0):
        for ch, v in terms:
            w2[o, ch, 1, 1] += scale * v

    def border(o, terms, side, scale=1.0):
        # side 'L': dark on the left, not dark on the right; 'R': mirror;
        # 'U': dark above; 'D': dark below
        for ch, v in terms:
            for j in range(3):
                if side == 'L':
                    w2[o, ch, j, 0] += scale * v / 3.0; w2[o, ch, j, 2] -= scale * v / 3.0
                elif side == 'R':
                    w2[o, ch, j, 2] += scale * v / 3.0; w2[o, ch, j, 0] -= scale * v / 3.0
                elif side == 'U':
                    w2[o, ch, 0, j] += scale * v / 3.0; w2[o, ch, 2, j] -= scale * v / 3.0
                else:
                    w2[o, ch, 2, j] += scale * v / 3.0; w2[o, ch, 0, j] -= scale * v / 3.0

    EDG = [(EHP, 1.0), (EHN, 1.0), (EVP, 1.0), (EVN, 1.0)]
    LED = [(LHP, 1.0), (LHN, 1.0), (LVP, 1.0), (LVN, 1.0)]
    DC = [(D48, k), (D34, -k), (D06, -kb)]            # dark (<0.34..0.48), zero on black
    DK2 = [(D34, k), (D20, -k), (D06, -kb)]           # very dark (<0.20..0.34), zero on black
    DL = [(D62, k), (D48, -k), (D06, -kb)]            # darkish (<0.48..0.62), zero on black

    ctr(0, [(D06, kb)])                                   # black padding (probe, weight 0)
    for o in range(1, 9):                                 # low-threshold edges x 8 regions
        ctr(o, LED, 0.25)
    for o in range(9, 13):                                # coarse border, dark left x 4 regions
        border(o, DC, 'L'); b2[o] = -0.3
    for o in range(13, 17):                               # coarse border, dark right x 4 regions
        border(o, DC, 'R'); b2[o] = -0.3
    ctr(17, LED, 2.0); ctr(17, EDG, -2.0)                 # capped edges: presence, not strength (probe)
    ctr(18, [(LVP, 0.5), (LVN, 0.5)])                     # low-threshold vertical edges (probe)
    ctr(19, [(LHP, 0.5), (LHN, 0.5)])                     # low-threshold horizontal edges (probe)
    border(20, [(D76, 1.0)], 'L', 0.5); b2[20] = -0.1     # coarse linear gradients (probes)
    border(21, [(D76, 1.0)], 'R', 0.5); b2[21] = -0.1
    border(22, [(D76, 1.0)], 'U', 0.5); b2[22] = -0.1
    border(23, [(D76, 1.0)], 'D', 0.5); b2[23] = -0.1
    border(24, DK2, 'L'); b2[24] = -0.3                   # borders with darker threshold (probes)
    border(25, DK2, 'R'); b2[25] = -0.3
    border(26, DL, 'L'); b2[26] = -0.3                    # borders with lighter threshold (probes)
    border(27, DL, 'R'); b2[27] = -0.3
    ctr(28, [(ZHP, 0.5), (ZHN, 0.5)])                     # near-zero-threshold horizontal edges (probe)
    ctr(29, EDG, 0.25)                                    # old-threshold total edges (reference probe)
    # rib detector: upper rib edge (bright below) AND lower rib edge 4 px further down
    w2[30, LHP, 0, 1] += 4.0; w2[30, EHP, 0, 1] -= 4.0
    w2[30, LHN, 1, 1] += 4.0; w2[30, EHN, 1, 1] -= 4.0
    b2[30] = -0.64
    # intercostal gap: lower rib edge above AND upper edge of the next rib 8 px below
    w2[31, LHN, 0, 1] += 4.0; w2[31, EHN, 0, 1] -= 4.0
    w2[31, LHP, 2, 1] += 4.0; w2[31, EHP, 2, 1] -= 4.0
    b2[31] = -0.64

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

    edge_w = [-1.5, -1.0, -1.0, -2.0, -5.0, -5.0, -0.5, -0.5]

    fcw = np.zeros((32, 4, 4))
    for i in range(8):
        fcw[1 + i] = edge_w[i] * REG[i]
    for base in (9, 13):                      # coarse borders, left and right
        fcw[base + 0] = -3.0 * RCEN
        fcw[base + 1] = -2.0 * RLAT
        fcw[base + 2] = -0.02 * R0            # probe
        fcw[base + 3] = -0.02 * R3            # probe

    gscale = 0.75
    fc_w = (gscale * fcw).reshape(1, 512)     # index = channel*16 + row*4 + col
    fc_b = np.array([7.1])

    return {
        "conv1.weight": w1.astype(np.float32),
        "conv1.bias": b1.astype(np.float32),
        "conv2.weight": w2.astype(np.float32),
        "conv2.bias": b2.astype(np.float32),
        "fc.weight": fc_w.astype(np.float32),
        "fc.bias": fc_b.astype(np.float32),
    }
