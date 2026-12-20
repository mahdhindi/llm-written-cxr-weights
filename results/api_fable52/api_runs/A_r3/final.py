# weights_zeroshot.py
import numpy as np
import math

def make_weights():
    """Return {name: array} with exactly the shapes above."""
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float64)
    c1b = np.zeros(16, dtype=np.float64)
    c2w = np.zeros((32, 16, 3, 3), dtype=np.float64)
    c2b = np.zeros(32, dtype=np.float64)
    fw = np.zeros((1, 512), dtype=np.float64)
    fb = np.zeros(1, dtype=np.float64)

    # ---------------- conv1 ----------------
    sigma = 1.2
    g = np.zeros((5, 5), dtype=np.float64)
    for i in range(5):
        for j in range(5):
            y = i - 2
            x = j - 2
            g[i, j] = math.exp(-(x * x + y * y) / (2.0 * sigma * sigma))
    g = g / g.sum()

    # channel 0: local brightness (Gaussian blur)
    c1w[0, 0] = g
    c1b[0] = 0.0

    # channels 1..7: darkness ramps relu(t - blur)
    T = [0.04, 0.10, 0.18, 0.28, 0.38, 0.48, 0.58]
    for k, t in enumerate(T):
        c1w[1 + k, 0] = -g
        c1b[1 + k] = t

    # channels 8..15: fine oriented edges (derivative of Gaussian), 8 directions
    for k in range(8):
        th = k * math.pi / 4.0
        e = np.zeros((5, 5), dtype=np.float64)
        for i in range(5):
            for j in range(5):
                y = i - 2
                x = j - 2
                e[i, j] = (x * math.cos(th) + y * math.sin(th)) * \
                    math.exp(-(x * x + y * y) / (2.0 * sigma * sigma))
        e = e * (2.0 / np.abs(e).sum())   # unit step edge -> response ~1
        c1w[8 + k, 0] = e
        c1b[8 + k] = -0.02

    # ---------------- conv2 ----------------
    # channels 0..6: pass-through of the 7 darkness ramps
    for k in range(7):
        c2w[k, 1 + k, 1, 1] = 1.0

    # channels 7..10: coarse edges on the pooled brightness map
    gain = 4.0
    margin = 0.06
    sobx = np.array([[-1.0, 0.0, 1.0],
                     [-2.0, 0.0, 2.0],
                     [-1.0, 0.0, 1.0]]) / 4.0   # brighter to the right
    soby = sobx.T.copy()                        # brighter below
    c2w[7, 0] = gain * sobx      # Gx+ : dark -> bright going right
    c2w[8, 0] = -gain * sobx     # Gx- : bright -> dark going right
    c2w[9, 0] = gain * soby      # Gy+ : dark above, bright below
    c2w[10, 0] = -gain * soby    # Gy- : bright above, dark below
    for ch in (7, 8, 9, 10):
        c2b[ch] = -gain * margin

    # channel 11: fine edge energy (sum over 8 orientations)
    for k in range(8):
        c2w[11, 8 + k, 1, 1] = 1.0
    c2b[11] = -0.05

    # channels 12..31 unused (zero)

    # ---------------- fc ----------------
    def ramp_coefs(vals):
        # vals: desired function values at intensities [0] + T (8 numbers, last = 0);
        # function is 0 above T[-1].  Returns coefficients a_k such that
        # F(m) = sum_k a_k * relu(T[k] - m).
        knots = [0.0] + T
        K = len(T)
        slopes = []
        for k in range(1, K + 1):
            slopes.append((vals[k] - vals[k - 1]) / (knots[k] - knots[k - 1]))
        a = [0.0] * K
        for k in range(K, 0, -1):
            s_k = slopes[k - 1]
            s_next = slopes[k] if k < K else 0.0
            a[k - 1] = s_next - s_k
        return a

    def add_profile(row, col, weight, vals):
        a = ramp_coefs(vals)
        for k in range(len(T)):
            fw[0, k * 16 + row * 4 + col] += weight * a[k]

    def add(ch, row, col, w):
        fw[0, ch * 16 + row * 4 + col] += w

    # intensity:       0     .04    .10    .18    .28    .38    .48   .58
    lung_central = [0.0, -0.5, -1.0, -1.0, -0.85, -0.5, -0.2, 0.0]
    lung_lateral = [0.0,  0.0, -0.6, -1.0, -0.85, -0.5, -0.2, 0.0]
    black_only   = [1.0,  0.0,  0.0,  0.0,  0.0,   0.0,  0.0, 0.0]

    # aerated (dark-grey) lung -> normal
    for r in (1, 2):
        for c in (1, 2):
            add_profile(r, c, 2.5, lung_central)
        for c in (0, 3):
            add_profile(r, c, 1.4, lung_lateral)

    # padding-bar (pure black) fraction in top / bottom rows -> pneumonia
    for c in (1, 2):
        add_profile(3, c, 2.5, black_only)
        add_profile(0, c, 1.0, black_only)
    for c in (0, 3):
        add_profile(3, c, 1.25, black_only)
        add_profile(0, c, 0.4, black_only)

    # coarse anatomical borders (crisp, high contrast -> normal)
    w_c = -1.75
    w_l = -1.0
    for r in (1, 2):
        add(7, r, 1, w_c)   # right heart / mediastinal border: dark -> bright
        add(8, r, 2, w_c)   # left heart border: bright -> dark
        add(8, r, 0, w_l)   # right chest wall -> lung: bright -> dark
        add(7, r, 3, w_l)   # lung -> left chest wall: dark -> bright
    add(9, 2, 1, w_c)       # diaphragm: dark above, bright below
    add(9, 2, 2, w_c)
    add(9, 2, 0, w_l)
    add(9, 2, 3, w_l)
    add(10, 1, 1, -0.75)    # lung apex: bright above, dark below
    add(10, 1, 2, -0.75)

    # fine edge energy in central lung cells (crisp markings -> normal), weak
    for r in (1, 2):
        for c in (1, 2):
            add(11, r, c, -2.0)

    # bias: centres the estimated normal / pneumonia midpoint, tilted to the prior
    fb[0] = 2.4

    return {
        "conv1.weight": c1w.astype(np.float32),
        "conv1.bias": c1b.astype(np.float32),
        "conv2.weight": c2w.astype(np.float32),
        "conv2.bias": c2b.astype(np.float32),
        "fc.weight": fw.astype(np.float32),
        "fc.bias": fb.astype(np.float32),
    }
