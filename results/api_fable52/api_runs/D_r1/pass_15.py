# weights_examples_practice_v15.py
# Baseline + change B (exposure reference -1.5) + change F (structure channels x 1.5).
# Change G (pass 14, structure x 2.0) reverted. Changes A, C, D, E reverted.
# Change H (new): fc weights of the coarse border channels (conv2 ch 12-15) x 2.0;
# raw bias 13.3 -> 14.5 to compensate.
import numpy as np
import math

def make_weights():
    # ---------------- conv1 ----------------
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float64)
    c1b = np.zeros(16, dtype=np.float64)
    box = np.full((5, 5), 1.0 / 25.0)

    c1w[0, 0] = box                               # 0: local mean brightness m
    # 1: spare (zeros)
    c1w[2, 0] = -16.0 * box; c1b[2] = 0.8         # 2: true black (m < 0.05)
    c1w[3, 0] = -box;        c1b[3] = 0.42        # 3: relu(0.42 - m)
    c1w[4, 0] = -box;        c1b[4] = 0.27        # 4: relu(0.27 - m)
    for ch, t in ((5, 0.30), (6, 0.42), (7, 0.60), (8, 0.72)):
        c1w[ch, 0] = box; c1b[ch] = -t            # 5-8: relu(m - t)

    wy = np.array([-1.0, -2.0, 0.0, 2.0, 1.0]) / 3.0   # derivative (unit step -> 1)
    ws = np.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 9.0     # smoothing
    gy = np.outer(wy, ws)                         # positive when brighter below
    gx = np.outer(ws, wy)                         # positive when brighter to the right
    c1w[9, 0] = gy;  c1w[10, 0] = -gy
    c1w[11, 0] = gx; c1w[12, 0] = -gx

    cs = -box.copy()
    cs[1:4, 1:4] += 1.0 / 9.0                     # 3x3 mean minus 5x5 mean
    c1w[13, 0] = cs; c1w[14, 0] = -cs
    # 15: spare (zeros)

    # ---------------- conv2 ----------------
    c2w = np.zeros((32, 16, 3, 3), dtype=np.float64)
    c2b = np.zeros(32, dtype=np.float64)

    def ctr(k, ch, w):
        c2w[k, ch, 1, 1] += w

    def bx(k, ch, w):
        c2w[k, ch, :, :] += w

    EDGES = (9, 10, 11, 12)

    # 0: dark lung (not black)
    ctr(0, 3, 1.0 / 0.15); ctr(0, 4, -1.0 / 0.15); bx(0, 2, -0.5)

    # 1: haze = mid-grey band (plateau 0.42-0.60) AND low edge energy
    s = 1.3 / 0.12
    ctr(1, 5, s); ctr(1, 6, -s); ctr(1, 7, -s); ctr(1, 8, s)
    for e in EDGES:
        bx(1, e, -8.0 / 9.0)
    bx(1, 2, -0.5)

    # 2: rib contrast = 10 * (mean edge energy - 0.04)
    for e in EDGES:
        bx(2, e, 10.0 / 9.0)
    c2b[2] = -0.4; bx(2, 2, -1.5)

    # 3: brightness with black filled in as 0.6
    ctr(3, 0, 1.0); ctr(3, 2, 0.75)

    # 4: bright fraction (ramp 0.60 -> 0.72)
    ctr(4, 7, 1.0 / 0.12); ctr(4, 8, -1.0 / 0.12)

    # 5: black fraction (diagnostic, fc weight 0)
    ctr(5, 2, 1.25)

    # 6-9: individual edge polarities
    for k, e in zip((6, 7, 8, 9), EDGES):
        bx(k, e, 15.0 / 9.0); c2b[k] = -0.225; bx(k, 2, -1.5)

    # 10: fine detail energy
    bx(10, 13, 25.0 / 9.0); bx(10, 14, 25.0 / 9.0); c2b[10] = -0.5; bx(10, 2, -1.5)

    # 11: aerated lung = dark AND ribs nearby
    ctr(11, 3, 3.0 / 0.15); ctr(11, 4, -3.0 / 0.15)
    for e in EDGES:
        bx(11, e, 10.0 / 9.0)
    c2b[11] = -3.4; bx(11, 2, -1.5)

    # 12/13: coarse horizontal brightness step (brighter to right / to left)
    c2w[12, 0, :, 2] += 4.0 / 3.0; c2w[12, 0, :, 0] -= 4.0 / 3.0
    c2w[13, 0, :, 0] += 4.0 / 3.0; c2w[13, 0, :, 2] -= 4.0 / 3.0
    # 14/15: coarse vertical brightness step (brighter below / above)
    c2w[14, 0, 2, :] += 4.0 / 3.0; c2w[14, 0, 0, :] -= 4.0 / 3.0
    c2w[15, 0, 0, :] += 4.0 / 3.0; c2w[15, 0, 2, :] -= 4.0 / 3.0
    for k in (12, 13, 14, 15):
        c2b[k] = -0.32; bx(k, 2, -1.5)

    # ---------------- fc ----------------
    fw = np.zeros((32, 4, 4), dtype=np.float64)

    L = np.zeros((4, 4))                          # lung zone
    L[1] = [0.5, 1.0, 1.0, 0.5]
    L[2] = [0.5, 1.0, 1.0, 0.5]
    Lc = np.zeros((4, 4))                         # central lung zone (for haze)
    Lc[1] = [0.3, 1.0, 1.0, 0.3]
    Lc[2] = [0.3, 1.0, 1.0, 0.3]

    STRUCT = 1.5                                  # change F: structure channels x 1.5 (G reverted)
    BORDER = 2.0                                  # change H: coarse border channels x 2.0

    fw[0] = -1.0 * L                              # dark lung -> normal
    fw[1] = 2.0 * Lc                              # haze -> pneumonia
    fw[2] = -0.6 * STRUCT * L                     # rib contrast -> normal

    REF = -1.5                                    # change B: balanced exposure reference
    fw[3, 0] = REF                                # exposure reference (top)
    fw[3, 1] = [1.0, 2.0, 2.0, 1.0]               # bright lung zone -> pneumonia
    fw[3, 2] = [1.0, 2.0, 2.0, 1.0]
    fw[3, 3] = REF                                # exposure reference (bottom)

    fw[4, 1] = [0.25, 0.0, 0.0, 0.25]             # white lateral / lower zones
    fw[4, 2] = [0.5, 0.25, 0.25, 0.5]

    # fw[5] stays zero: bar size is not used as evidence

    for k in (6, 7, 8, 9):
        fw[k] = -0.4 * STRUCT * L                 # crisp edges -> normal
    fw[10] = -0.3 * L                             # fine detail -> normal
    fw[11] = -1.0 * L                             # aerated ribbed lung -> normal

    for r in (1, 2):                              # sharp heart / chest-wall borders
        fw[12, r] = [0.0, -0.5 * BORDER, -0.25 * BORDER, -0.5 * BORDER]
        fw[13, r] = [-0.5 * BORDER, -0.25 * BORDER, -0.5 * BORDER, 0.0]

    fw[14, 2] = -0.5 * BORDER                     # sharp diaphragm -> normal
    fw[14, 3] = -0.25 * BORDER
    fw[15, 1] = -0.2 * BORDER

    G = 0.3                                       # global evidence scale
    fcw = (G * fw).reshape(1, 512)
    fcb = np.array([G * 14.5])                    # bias compensated for change H

    return {
        "conv1.weight": c1w.astype(np.float32),
        "conv1.bias": c1b.astype(np.float32),
        "conv2.weight": c2w.astype(np.float32),
        "conv2.bias": c2b.astype(np.float32),
        "fc.weight": fcw.astype(np.float32),
        "fc.bias": fcb.astype(np.float32),
    }
