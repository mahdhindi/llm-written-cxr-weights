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

    # 12..13 : centre-surround (thin bright / thin dark structures)
    a = np.array([0.0, 1.0, 2.0, 1.0, 0.0]) / 4.0
    LAP = 2.0 * (np.outer(a, a) - np.full((5, 5), 1.0 / 25.0))
    c1w[12, 0] = LAP
    c1w[13, 0] = -LAP
    c1b[12] = -0.01
    c1b[13] = -0.01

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
    # black bin: 10*(d1 - d0)
    c2w[0, 1, 1, 1] = 10.0
    c2w[0, 0, 1, 1] = -10.0
    # triangular bins centred at t_1..t_6
    for k in range(1, 7):
        c2w[k, k - 1, 1, 1] = 10.0
        c2w[k, k, 1, 1] = -20.0
        c2w[k, k + 1, 1, 1] = 10.0
    # bright bin: 1 - 10*(d7 - d6)
    c2w[7, 7, 1, 1] = -10.0
    c2w[7, 6, 1, 1] = 10.0
    c2b[7] = 1.0

    # 8..15 : 3x3-averaged edge / texture maps
    EG = 4.0
    edge_src = [8, 9, 10, 11, 12, 13, 14, 15]
    for j, src in enumerate(edge_src):
        c2w[8 + j, src, :, :] = EG / 9.0

    # 16..19 : crisp (strong) signed edges
    for j, src in enumerate([8, 9, 10, 11]):
        c2w[16 + j, src, 1, 1] = EG
        c2b[16 + j] = -EG * 0.12

    # helpers for gates (centre tap on hinge channels)
    def add_aerated(ch, s):
        # A = 10*(d4-d3) - 10*(d1-d0): 1 for local gray in [0.16, 0.36]
        c2w[ch, 4, 1, 1] += 10.0 * s
        c2w[ch, 3, 1, 1] += -10.0 * s
        c2w[ch, 1, 1, 1] += -10.0 * s
        c2w[ch, 0, 1, 1] += 10.0 * s

    def add_hazy(ch, s):
        # H = 10*(d7-d6) - 10*(d4-d3): 1 for local gray in [0.46, 0.66]
        c2w[ch, 7, 1, 1] += 10.0 * s
        c2w[ch, 6, 1, 1] += -10.0 * s
        c2w[ch, 4, 1, 1] += -10.0 * s
        c2w[ch, 3, 1, 1] += 10.0 * s

    grad_src = [8, 9, 10, 11, 14, 15]
    lap_src = [12, 13]
    GE = 2.0   # gain on summed gradient channels
    GL = 4.0   # gain on summed centre-surround channels

    # 20 : edges inside aerated lung
    for src in grad_src:
        c2w[20, src, :, :] = GE / 9.0
    add_aerated(20, 1.0)
    c2b[20] = -1.0
    # 21 : fine texture inside aerated lung
    for src in lap_src:
        c2w[21, src, :, :] = GL / 9.0
    add_aerated(21, 1.0)
    c2b[21] = -1.0
    # 22 : fine texture inside hazy gray
    for src in lap_src:
        c2w[22, src, :, :] = GL / 9.0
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
    # 25..31 : spare, all zero

    # ---------------- fc ----------------
    # lung prior over the 4x4 grid (row 0 = top, col 0 = image left = patient's right)
    L = np.array([[0.10, 0.30, 0.30, 0.10],
                  [0.60, 1.00, 0.90, 0.60],
                  [0.60, 0.90, 0.60, 0.60],
                  [0.00, 0.00, 0.00, 0.00]])

    def set_fc(ch, value, cellmap):
        for r in range(4):
            for c in range(4):
                fcw[0, ch * 16 + r * 4 + c] = value * cellmap[r, c]

    # value of each gray band inside lung cells
    # bins: black, 0.16, 0.26, 0.36, 0.46, 0.56, 0.66, bright
    v_bins = [0.0, -1.0, -2.0, -1.5, 0.0, 1.5, 2.0, 0.5]
    for ch in range(8):
        set_fc(ch, v_bins[ch], L)

    # edge / texture / gated channels (8..24): zero weight in practice pass 1
    EDGE_ON = 0.0
    for ch in range(8, 25):
        set_fc(ch, 0.0 * EDGE_ON, L)

    fcb[0] = 0.5

    return {
        "conv1.weight": c1w.astype(np.float32),
        "conv1.bias": c1b.astype(np.float32),
        "conv2.weight": c2w.astype(np.float32),
        "conv2.bias": c2b.astype(np.float32),
        "fc.weight": fcw.astype(np.float32),
        "fc.bias": fcb.astype(np.float32),
    }
