# weights_examples.py
import numpy as np
import math

def make_weights():
    """Return {name: array} with exactly the shapes above."""
    # ---------------- conv1 ----------------
    b = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0          # binomial smoothing
    B = np.outer(b, b)                                       # 5x5 blur, sum 1
    d = np.array([-1.0, -2.0, 0.0, 2.0, 1.0]) / 3.0          # derivative, step of height h -> h
    GY = np.outer(d, b)                                      # + when brighter below
    GX = np.outer(b, d)                                      # + when brighter to the right

    T0 = 0.03                                                # "pure black" knot
    T = [0.15, 0.27, 0.39, 0.51, 0.63, 0.75]                 # darkness knots
    STEP = 0.12
    EG, ETH = 4.0, 0.06                                      # edge gain / noise threshold

    c1w = np.zeros((16, 1, 5, 5), dtype=np.float64)
    c1b = np.zeros(16, dtype=np.float64)
    # ch0: constant 1
    c1b[0] = 1.0
    # ch1: black indicator  relu(1 - blur/0.03)
    c1w[1, 0] = -B / T0
    c1b[1] = 1.0
    # ch2..7: darkness ramps relu((t - blur)/0.12)
    for k, t in enumerate(T):
        c1w[2 + k, 0] = -B / STEP
        c1b[2 + k] = t / STEP
    # ch8..15: 8 directional gradients
    r2 = 1.0 / math.sqrt(2.0)
    dirs = [GY, -GY, GX, -GX,
            (GY + GX) * r2, -(GY + GX) * r2,
            (GY - GX) * r2, -(GY - GX) * r2]
    for k, K in enumerate(dirs):
        c1w[8 + k, 0] = EG * K
        c1b[8 + k] = -ETH

    # ---------------- conv2 ----------------
    c2w = np.zeros((32, 16, 3, 3), dtype=np.float64)
    c2b = np.zeros(32, dtype=np.float64)
    CONST, BLK = 0, 1
    D15, D27, D39, D51, D63, D75 = 2, 3, 4, 5, 6, 7
    EDGES = list(range(8, 16))
    KC, KB = 3.0, 3.0                                        # frame / black gating strength

    def gate(ch):
        # 0 in the interior; strongly negative on the frame border or next to pure black
        c2w[ch, CONST, :, :] += KC
        c2b[ch] -= 9.0 * KC
        c2w[ch, BLK, :, :] -= KB

    def centre(ch, inp, w):
        c2w[ch, inp, 1, 1] += w

    def spread(ch, inp, w):
        # half on the centre, half as a 3x3 average
        c2w[ch, inp, :, :] += 0.5 * w / 9.0
        c2w[ch, inp, 1, 1] += 0.5 * w

    def edges(ch, w):
        for e in EDGES:
            centre(ch, e, w)

    # soft histogram of local-minimum brightness (tents of half-width 0.12)
    # ch0: peak 0.15
    centre(0, D27, 1.0); centre(0, D15, -2.0); centre(0, BLK, 0.25); gate(0)
    # ch1: peak 0.27
    centre(1, D39, 1.0); centre(1, D27, -2.0); centre(1, D15, 1.0); gate(1)
    # ch2: peak 0.39
    centre(2, D51, 1.0); centre(2, D39, -2.0); centre(2, D27, 1.0); gate(2)
    # ch3: peak 0.51
    centre(3, D63, 1.0); centre(3, D51, -2.0); centre(3, D39, 1.0); gate(3)
    # ch4: peak 0.63
    centre(4, D75, 1.0); centre(4, D63, -2.0); centre(4, D51, 1.0); gate(4)
    # ch5: bright (ramp 0.63 -> 0.75, then 1)
    c2b[5] += 1.0; centre(5, D75, -1.0); centre(5, D63, 1.0); gate(5)

    # edge energy E = sum(8 directions)/2.5  (~4x step height per edge), three thresholds
    for ch, th in ((6, 0.4), (7, 1.0), (8, 1.8)):
        edges(ch, 0.4)
        c2b[ch] -= th
        gate(ch)

    # crisp aerated lung: q = E + 1.5*dark - 1.5,
    # dark = trapezoid over min-brightness (1 on 0.15..0.27, 0.5 at 0.39, 0 at 0.03 and 0.51)
    for ch, th in ((9, 0.1), (10, 0.7)):
        edges(ch, 0.4)
        spread(ch, D51, 1.5 * 0.5)
        spread(ch, D27, 1.5 * -0.5)
        spread(ch, D15, 1.5 * -1.0)
        spread(ch, BLK, 1.5 * 0.25)
        c2b[ch] -= 1.5 + th
        gate(ch)

    # smooth haze: mid-grey (trapezoid 0.27..0.63, flat 0.39..0.51) minus 0.7*E
    spread(11, D63, 1.0); spread(11, D51, -1.0); spread(11, D39, -1.0); spread(11, D27, 1.0)
    edges(11, -0.7 * 0.4)
    gate(11)

    # ---------------- fc ----------------
    L = np.array([[0.00, 0.20, 0.20, 0.00],
                  [0.70, 1.00, 1.00, 0.70],
                  [0.70, 1.00, 1.00, 0.70],
                  [0.15, 0.00, 0.00, 0.15]])                 # aerated-lung evidence map
    M = np.array([[0.00, 0.20, 0.20, 0.00],
                  [0.50, 1.00, 1.00, 0.50],
                  [0.50, 1.00, 1.00, 0.50],
                  [0.00, 0.00, 0.00, 0.00]])                 # haze evidence map

    fc = np.zeros((32, 4, 4), dtype=np.float64)
    fc[0] = -0.30 * L          # dark air (0.15)            -> normal
    fc[1] = -0.25 * L          # dark air (0.27)            -> normal
    fc[2] = 0.0 * L            # 0.39: ambiguous
    fc[3] = 0.20 * M           # grey lung (0.51)           -> pneumonia
    fc[4] = 0.15 * M           # denser (0.63)              -> pneumonia
    fc[5] = 0.05 * M           # bright tissue in lung zone -> weak pneumonia

    we1, we2 = -0.15, -0.25    # bounded "edge present" / "strong edge present" -> normal
    fc[6] = (we1 / 0.6) * L
    fc[7] = (-we1 / 0.6 + we2 / 0.8) * L
    fc[8] = (-we2 / 0.8) * L

    wq = -0.50                 # bounded "crisp aerated lung" -> normal
    fc[9] = (wq / 0.6) * L
    fc[10] = (-wq / 0.6) * L

    fc[11] = 0.40 * M          # smooth haze -> pneumonia

    fcw = fc.reshape(1, 512)   # index = channel*16 + row*4 + col
    fcb = np.array([1.4], dtype=np.float64)

    return {
        "conv1.weight": c1w.astype(np.float32),
        "conv1.bias": c1b.astype(np.float32),
        "conv2.weight": c2w.astype(np.float32),
        "conv2.bias": c2b.astype(np.float32),
        "fc.weight": fcw.astype(np.float32),
        "fc.bias": fcb.astype(np.float32),
    }
