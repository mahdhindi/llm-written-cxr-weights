# weights_zeroshot.py
import numpy as np
import math

def make_weights():
    """Return {name: array} with exactly the shapes above."""
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float64)
    c1b = np.zeros(16, dtype=np.float64)
    c2w = np.zeros((32, 16, 3, 3), dtype=np.float64)
    c2b = np.zeros(32, dtype=np.float64)
    fcw = np.zeros((1, 512), dtype=np.float64)
    fcb = np.zeros(1, dtype=np.float64)

    # ---------------- conv1 ----------------
    # 0..7 : darkness hinges  relu(t_k - blur(I)),  t_k = 0.06 + 0.10 k
    #        (not used by the output; tested in pass 1 and dropped)
    g1 = np.array([math.exp(-((i - 2) ** 2) / 2.0) for i in range(5)])
    g1 = g1 / g1.sum()
    G = np.outer(g1, g1)                       # 5x5 Gaussian, sum 1
    T = [0.06 + 0.10 * k for k in range(8)]
    for k in range(8):
        c1w[k, 0] = -G
        c1b[k] = T[k]

    # 8..11 : signed edges (unit step -> response 1)
    kx = np.array([-1.0, -2.0, 0.0, 2.0, 1.0])
    sy = np.array([1.0, 2.0, 3.0, 2.0, 1.0])
    sy = sy / sy.sum()
    GX = np.outer(sy, kx) / 3.0                # bright to the right
    GY = GX.T.copy()                           # bright below
    c1w[8, 0] = GX
    c1w[9, 0] = -GX
    c1w[10, 0] = GY
    c1w[11, 0] = -GY
    for ch in (8, 9, 10, 11):
        c1b[ch] = -0.02

    # 12 : centre-surround, thin bright structures (not used by the output)
    a = np.array([0.0, 1.0, 2.0, 1.0, 0.0]) / 4.0
    LAP = 2.0 * (np.outer(a, a) - np.full((5, 5), 1.0 / 25.0))
    c1w[12, 0] = LAP
    c1b[12] = -0.01

    # 13 : plain blurred intensity (not used by the output)
    c1w[13, 0] = G
    c1b[13] = 0.0

    # 14..15 : diagonal edges (bright to lower-right, bright to lower-left)
    D1 = np.zeros((5, 5))
    D2 = np.zeros((5, 5))
    for r in range(5):
        for c in range(5):
            D1[r, c] = ((r - 2) + (c - 2)) * G[r, c]
            D2[r, c] = ((r - 2) - (c - 2)) * G[r, c]
    D1 = D1 / D1[D1 > 0].sum()
    D2 = D2 / D2[D2 > 0].sum()
    c1w[14, 0] = D1
    c1w[15, 0] = D2
    c1b[14] = -0.02
    c1b[15] = -0.02

    # ---------------- conv2 ----------------
    # 0..7 : soft intensity histogram (partition of unity), centre tap only
    #        (zero output weight)
    c2w[0, 1, 1, 1] = 10.0
    c2w[0, 0, 1, 1] = -10.0
    for k in range(1, 7):
        c2w[k, k - 1, 1, 1] = 10.0
        c2w[k, k, 1, 1] = -20.0
        c2w[k, k + 1, 1, 1] = 10.0
    c2w[7, 7, 1, 1] = -10.0
    c2w[7, 6, 1, 1] = 10.0
    c2b[7] = 1.0

    # 8..11, 14, 15 : 3x3-averaged signed gradient maps; 12 : thin-bright map
    EG = 4.0
    for ch in (8, 9, 10, 11, 12, 14, 15):
        c2w[ch, ch, :, :] = EG / 9.0
    # 13 : 3x3 mean of blurred intensity (gain 1)
    c2w[13, 13, :, :] = 1.0 / 9.0

    # 16..19, 29, 30 : excess of each averaged edge map above the cap
    #   relu(EG * (mean3x3(edge) - CAP)); fine map minus this = min(fine map, EG*CAP)
    CAP = 0.10
    grad_src = [8, 9, 10, 11, 14, 15]
    excess_ch = [16, 17, 18, 19, 29, 30]
    for ch, src in zip(excess_ch, grad_src):
        c2w[ch, src, :, :] = EG / 9.0
        c2b[ch] = -EG * CAP

    # helpers for gates (centre tap on hinge channels)
    def add_aerated(ch, s):
        c2w[ch, 4, 1, 1] += 10.0 * s
        c2w[ch, 3, 1, 1] += -10.0 * s
        c2w[ch, 1, 1, 1] += -10.0 * s
        c2w[ch, 0, 1, 1] += 10.0 * s

    def add_hazy(ch, s):
        c2w[ch, 7, 1, 1] += 10.0 * s
        c2w[ch, 6, 1, 1] += -10.0 * s
        c2w[ch, 4, 1, 1] += -10.0 * s
        c2w[ch, 3, 1, 1] += 10.0 * s

    GE = 2.0
    GL = 4.0

    # 20..24 : gated combinations (zero output weight)
    # 20 : edges inside aerated lung
    for src in grad_src:
        c2w[20, src, :, :] = GE / 9.0
    add_aerated(20, 1.0)
    c2b[20] = -1.0
    # 21 : fine bright texture inside aerated lung
    c2w[21, 12, :, :] = GL / 9.0
    add_aerated(21, 1.0)
    c2b[21] = -1.0
    # 22 : fine bright texture inside hazy gray
    c2w[22, 12, :, :] = GL / 9.0
    add_hazy(22, 1.0)
    c2b[22] = -1.0
    # 23 : smooth hazy gray (no edges)
    for src in grad_src:
        c2w[23, src, :, :] = -GE / 9.0
    add_hazy(23, 1.0)
    # 24 : smooth aerated lung (no edges)
    for src in grad_src:
        c2w[24, src, :, :] = -GE / 9.0
    add_aerated(24, 1.0)

    # 25..28 : coarse signed gradients (Sobel on blurred intensity at 56x56)
    #          (zero output weight)
    SX = np.array([[-1.0, 0.0, 1.0],
                   [-2.0, 0.0, 2.0],
                   [-1.0, 0.0, 1.0]]) / 4.0     # bright to the right
    SY = SX.T.copy()                             # bright below
    CG = 4.0
    c2w[25, 13] = CG * SX
    c2w[26, 13] = -CG * SX
    c2w[27, 13] = CG * SY
    c2w[28, 13] = -CG * SY
    for ch in (25, 26, 27, 28):
        c2b[ch] = -CG * 0.03
    # 31 : spare, all zero

    # ---------------- fc ----------------
    def set_fc(ch, value, cellmap):
        for r in range(4):
            for c in range(4):
                fcw[0, ch * 16 + r * 4 + c] = value * cellmap[r, c]

    # cell map: rows 1-2 only (rows 0 and 3 hold the padding-bar edge);
    # medial cells 1.0, lateral cells 0.3
    LE = np.array([[0.0, 0.0, 0.0, 0.0],
                   [0.3, 1.0, 1.0, 0.3],
                   [0.3, 1.0, 1.0, 0.3],
                   [0.0, 0.0, 0.0, 0.0]])

    # final readout: clipped fine edges = fine maps (-2.0) plus excess-above-cap (+2.0)
    # more clipped edge energy in the mid-image cells argues for NORMAL
    W_FINE = -2.0
    for ch in grad_src:
        set_fc(ch, W_FINE, LE)

    W_EXCESS = 2.0
    for ch in excess_ch:
        set_fc(ch, W_EXCESS, LE)

    # histogram, brightness, texture, gated and coarse channels have zero weight
    # (each was tested in a practice pass and not kept)

    # bias: mean centred bias over the three practice batches (about 6.57)
    # plus a lean of about 0.3 toward pneumonia (checked in pass 19)
    fcb[0] = 6.9

    return {
        "conv1.weight": c1w.astype(np.float32),
        "conv1.bias": c1b.astype(np.float32),
        "conv2.weight": c2w.astype(np.float32),
        "conv2.bias": c2b.astype(np.float32),
        "fc.weight": fcw.astype(np.float32),
        "fc.bias": fcb.astype(np.float32),
    }
