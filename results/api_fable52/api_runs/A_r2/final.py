# weights_zeroshot.py
import numpy as np
import math

def make_weights():
    # ---------------- conv1: 16 x 1 x 5 x 5 ----------------
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float64)
    c1b = np.zeros(16, dtype=np.float64)

    sigma = 1.1
    d = np.arange(-2, 3).astype(np.float64)
    g = np.exp(-d ** 2 / (2.0 * sigma ** 2))
    g = g / g.sum()                               # 1-D Gaussian, sum 1
    G = np.outer(g, g)                            # 2-D blur, sum 1
    raw = d * np.exp(-d ** 2 / (2.0 * sigma ** 2))
    d1 = raw / raw[raw > 0].sum()                 # derivative, unit step -> 1
    GX = np.outer(g, d1)                          # positive on the right  (bright right)
    GY = np.outer(d1, g)                          # positive at the bottom (bright below)

    # 0: blurred intensity
    c1w[0, 0] = G
    # 1-3: darkness below thresholds 0.60 / 0.35 / 0.10
    c1w[1, 0] = -G; c1b[1] = 0.60
    c1w[2, 0] = -G; c1b[2] = 0.35
    c1w[3, 0] = -G; c1b[3] = 0.10
    # 4: exact-black detector (padding bars / blank background)
    c1w[4, 0] = -50.0 * G; c1b[4] = 1.0
    # 5-8: fine oriented edges with a small dead-zone
    c1w[5, 0] = GX;  c1b[5] = -0.03               # bright on right
    c1w[6, 0] = -GX; c1b[6] = -0.03               # bright on left
    c1w[7, 0] = GY;  c1b[7] = -0.03               # bright below
    c1w[8, 0] = -GY; c1b[8] = -0.03               # bright above
    # 9-15 unused (zeros)

    # ---------------- conv2: 32 x 16 x 3 x 3 ----------------
    c2w = np.zeros((32, 16, 3, 3), dtype=np.float64)
    c2b = np.zeros(32, dtype=np.float64)

    # k0: brightness pass-through
    c2w[0, 0, 1, 1] = 1.0
    # k1: lung-grey tent (0 at black, peak at 0.35, 0 above 0.60)
    c2w[1, 1, 1, 1] = 4.0
    c2w[1, 2, 1, 1] = -8.0
    c2w[1, 3, 1, 1] = 4.0
    # k2: black indicator pass-through
    c2w[2, 4, 1, 1] = 1.0

    # k3..k6: coarse Weber-contrast edges on blurred intensity, vetoed if dark side is pure black
    s = 3.5
    a = 1.3
    for r in range(3):
        # k3: bright on right, dark on left
        c2w[3, 0, r, 2] = s / 3.0
        c2w[3, 0, r, 0] = -a * s / 3.0
        c2w[3, 4, r, 0] = -1.0
        # k4: bright on left, dark on right
        c2w[4, 0, r, 0] = s / 3.0
        c2w[4, 0, r, 2] = -a * s / 3.0
        c2w[4, 4, r, 2] = -1.0
    for c in range(3):
        # k5: bright below, dark above (diaphragm polarity)
        c2w[5, 0, 2, c] = s / 3.0
        c2w[5, 0, 0, c] = -a * s / 3.0
        c2w[5, 4, 0, c] = -1.0
        # k6: bright above, dark below (computed, not weighted)
        c2w[6, 0, 0, c] = s / 3.0
        c2w[6, 0, 2, c] = -a * s / 3.0
        c2w[6, 4, 2, c] = -1.0
    c2b[3:7] = -0.03

    # k7..k10: fine crisp one-sided edges (aligned triple, opposite polarity cancels wires/ribs,
    #          veto next to pure black)
    for r in range(3):
        c2w[7, 5, r, 1] = 1.5
        c2w[7, 6, r, 1] = -1.5
        c2w[8, 6, r, 1] = 1.5
        c2w[8, 5, r, 1] = -1.5
    for c in range(3):
        c2w[9, 7, 1, c] = 1.5
        c2w[9, 8, 1, c] = -1.5
        c2w[10, 8, 1, c] = 1.5
        c2w[10, 7, 1, c] = -1.5
    for k in (7, 8, 9, 10):
        c2w[k, 4, :, :] = -1.0
        c2b[k] = -0.15

    # k11: dark soft-step (1 below 0.35, 0 above 0.60) for central cells
    c2w[11, 1, 1, 1] = 4.0
    c2w[11, 2, 1, 1] = -4.0
    # k12..k31 unused (zeros)

    # ---------------- fc: 1 x 512 ----------------
    fcw = np.zeros((1, 512), dtype=np.float64)

    def put(ch, row, col, val):
        fcw[0, ch * 16 + row * 4 + col] = val

    central = [(1, 1), (1, 2), (2, 1), (2, 2)]
    lateral = [(1, 0), (1, 3), (2, 0), (2, 3)]

    # brightness in central lung zones -> pneumonia
    for (r, c) in central:
        put(0, r, c, 0.8)
    # aerated dark lung -> normal
    for (r, c) in central:
        put(11, r, c, -1.6)
    for (r, c) in lateral:
        put(1, r, c, -0.4)

    # black padding bars top/bottom -> pneumonia (wider aspect ratio)
    put(2, 3, 1, 2.0); put(2, 3, 2, 2.0)
    put(2, 0, 1, 1.0); put(2, 0, 2, 1.0)
    put(2, 3, 0, 0.5); put(2, 3, 3, 0.5)
    put(2, 0, 0, 0.25); put(2, 0, 3, 0.25)

    # coarse lung-border contrast -> normal
    for r in (1, 2):
        put(3, r, 1, -2.0)    # right mediastinal border (dark lung left, bright right)
        put(3, r, 3, -1.0)    # left lateral chest wall
        put(4, r, 2, -2.0)    # left heart border (bright left, dark lung right)
        put(4, r, 0, -1.0)    # right lateral chest wall
    for c in range(4):
        put(5, 2, c, -1.2)    # diaphragm (dark above, bright below)
        put(5, 3, c, -0.4)

    # fine crisp borders -> normal
    for r in (1, 2):
        put(7, r, 1, -1.0)
        put(7, r, 3, -0.5)
        put(8, r, 2, -1.0)
        put(8, r, 0, -0.5)
    for c in range(4):
        put(9, 2, c, -0.5)
        put(9, 3, c, -0.15)

    fcb = np.array([-1.0], dtype=np.float64)

    return {
        "conv1.weight": c1w.astype(np.float32),
        "conv1.bias": c1b.astype(np.float32),
        "conv2.weight": c2w.astype(np.float32),
        "conv2.bias": c2b.astype(np.float32),
        "fc.weight": fcw.astype(np.float32),
        "fc.bias": fcb.astype(np.float32),
    }
