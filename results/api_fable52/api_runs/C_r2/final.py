# weights_examples.py
import numpy as np
import math

def make_weights():
    # ------------------------------------------------------------------
    # conv1 : 16 filters, 5x5, stride 2
    # ------------------------------------------------------------------
    w1 = np.zeros((16, 1, 5, 5), dtype=np.float64)
    b1 = np.zeros(16, dtype=np.float64)

    # local-mean kernel, shifted so it (almost) never touches the conv zero padding
    a = np.array([0.0, 0.1, 0.4, 0.4, 0.1])
    box = np.outer(a, a)                      # sums to 1

    # ch0: pure-black detector (padding bars): 1 at m=0, 0 for m>=0.04
    w1[0, 0] = -25.0 * box
    b1[0] = 1.0

    # ch1..6: "darker than T" ramps  relu(T - m)
    thr = [0.22, 0.30, 0.38, 0.46, 0.54, 0.62]
    for i, t in enumerate(thr):
        w1[1 + i, 0] = -box
        b1[1 + i] = t

    # ch7..14: oriented derivative-of-Gaussian edges, direction k*45deg
    # k=0: brighter to the right, k=2: brighter below, k=4: brighter to the left, k=6: brighter above
    sigma = 1.2
    for k in range(8):
        ang = k * math.pi / 4.0
        dx, dy = math.cos(ang), math.sin(ang)
        K = np.zeros((5, 5), dtype=np.float64)
        for i in range(5):
            for j in range(5):
                y, x = i - 2, j - 2
                K[i, j] = (dx * x + dy * y) * math.exp(-(x * x + y * y) / (2.0 * sigma * sigma))
        K[np.abs(K) < 1e-12] = 0.0
        K = K / K[K > 0].sum()                # unit step edge -> response ~1
        K = K - K.mean()                      # exactly zero-sum
        w1[7 + k, 0] = K
        b1[7 + k] = -0.03

    # ch15: fine-detail centre-surround (thin bright lines)
    g3 = np.zeros((5, 5), dtype=np.float64)
    g3[1:4, 1:4] = np.outer([1.0, 2.0, 1.0], [1.0, 2.0, 1.0]) / 16.0
    g5 = np.outer([1.0, 4.0, 6.0, 4.0, 1.0], [1.0, 4.0, 6.0, 4.0, 1.0]) / 256.0
    w1[15, 0] = 4.0 * (g3 - g5)
    b1[15] = -0.03

    # ------------------------------------------------------------------
    # conv2 : 32 channels (12 used), 3x3
    # ------------------------------------------------------------------
    w2 = np.zeros((32, 16, 3, 3), dtype=np.float64)
    b2 = np.zeros(32, dtype=np.float64)

    KILL = 0
    T22, T30, T38, T46, T54, T62 = 1, 2, 3, 4, 5, 6
    E = 7            # edge channel for direction k is E + k
    FINE = 15
    KILL_STRENGTH = 6.0

    def add_kill(ch):
        w2[ch, KILL, :, :] -= KILL_STRENGTH

    # 0 DARK1: soft step, 0 above 0.46 -> 1 below 0.30
    w2[0, T46, 1, 1] = 1.0 / 0.16
    w2[0, T30, 1, 1] = -1.0 / 0.16
    add_kill(0)

    # 1 DARK2: soft step, 0 above 0.30 -> 1 below 0.22
    w2[1, T30, 1, 1] = 1.0 / 0.08
    w2[1, T22, 1, 1] = -1.0 / 0.08
    add_kill(1)

    # 2 HAZE: trapezoid band 0.30 / 0.38 ... 0.54 / 0.62, suppressed by dark neighbours
    w2[2, T62, 1, 1] += 12.5
    w2[2, T54, 1, 1] -= 12.5
    w2[2, T38, 1, 1] -= 12.5
    w2[2, T30, 1, 1] += 12.5
    for i in range(3):
        for j in range(3):
            if i == 1 and j == 1:
                continue
            w2[2, T30, i, j] -= 0.4 * 12.5
            w2[2, T22, i, j] += 0.4 * 12.5
    add_kill(2)

    # 3 SOLID: interior of large dark area: relu(2*mean3x3(DARK1) - 1)
    w2[3, T46, :, :] = 2.0 / (9.0 * 0.16)
    w2[3, T30, :, :] = -2.0 / (9.0 * 0.16)
    b2[3] = -1.0
    add_kill(3)

    # 4,5 EDGE_A / EDGE_B: all-orientation edge energy, two thresholds (clip built in fc)
    for ch, th in ((4, 0.10), (5, 0.40)):
        for c in range(E, 16):
            w2[ch, c, 1, 1] = 1.0
        b2[ch] = -th
        add_kill(ch)

    # 6,7 DIA_A / DIA_B: horizontally extended "dark above, bright below" edge
    for ch, th in ((6, 0.22), (7, 0.52)):
        w2[ch, E + 2, 1, 0] = 1.0 / 3.0
        w2[ch, E + 2, 1, 1] = 1.0 / 3.0
        w2[ch, E + 2, 1, 2] = 1.0 / 3.0
        w2[ch, E + 1, 1, 1] = 0.5
        w2[ch, E + 3, 1, 1] = 0.5
        b2[ch] = -th
        add_kill(ch)

    # 8,9 HBR_A / HBR_B: vertically extended "dark left, bright right" edge
    for ch, th in ((8, 0.22), (9, 0.52)):
        w2[ch, E + 0, 0, 1] = 1.0 / 3.0
        w2[ch, E + 0, 1, 1] = 1.0 / 3.0
        w2[ch, E + 0, 2, 1] = 1.0 / 3.0
        w2[ch, E + 1, 1, 1] = 0.5
        w2[ch, E + 7, 1, 1] = 0.5
        b2[ch] = -th
        add_kill(ch)

    # 10,11 HBL_A / HBL_B: vertically extended "bright left, dark right" edge
    for ch, th in ((10, 0.22), (11, 0.52)):
        w2[ch, E + 4, 0, 1] = 1.0 / 3.0
        w2[ch, E + 4, 1, 1] = 1.0 / 3.0
        w2[ch, E + 4, 2, 1] = 1.0 / 3.0
        w2[ch, E + 3, 1, 1] = 0.5
        w2[ch, E + 5, 1, 1] = 0.5
        b2[ch] = -th
        add_kill(ch)

    # channels 12..31 intentionally zero

    # ------------------------------------------------------------------
    # fc : [1, 512], index = channel*16 + row*4 + col
    # ------------------------------------------------------------------
    F = np.zeros((32, 4, 4), dtype=np.float64)
    central = [(1, 1), (1, 2), (2, 1), (2, 2)]
    lateral = [(1, 0), (1, 3), (2, 0), (2, 3)]

    def put(ch, cells, val):
        for (r, c) in cells:
            F[ch, r, c] += val

    # darkness (normal evidence) and haze (pneumonia evidence)
    put(0, central, -1.5); put(0, lateral, -0.6)      # DARK1
    put(1, central, -0.6); put(1, lateral, -0.3)      # DARK2
    put(2, central, +1.5); put(2, lateral, +0.4)      # HAZE
    put(3, central, -0.6); put(3, lateral, -0.3)      # SOLID

    # clipped edge energy: -(A - B)
    put(4, central, -3.0); put(4, lateral, -1.2)
    put(5, central, +3.0); put(5, lateral, +1.2)

    # diaphragm / costophrenic edge, rows 2-3, all columns
    dia_cells = [(r, c) for r in (2, 3) for c in range(4)]
    put(6, dia_cells, -3.0)
    put(7, dia_cells, +3.0)

    # heart / lung borders, polarity matched to anatomy
    hbr_cells = [(1, 1), (2, 1), (1, 3), (2, 3)]
    hbl_cells = [(1, 0), (2, 0), (1, 2), (2, 2)]
    put(8, hbr_cells, -3.0); put(9, hbr_cells, +3.0)
    put(10, hbl_cells, -3.0); put(11, hbl_cells, +3.0)

    SCALE = 0.5
    fc_w = (SCALE * F).reshape(1, 512)
    fc_b = np.array([SCALE * 6.0], dtype=np.float64)

    return {
        "conv1.weight": w1.astype(np.float32),
        "conv1.bias": b1.astype(np.float32),
        "conv2.weight": w2.astype(np.float32),
        "conv2.bias": b2.astype(np.float32),
        "fc.weight": fc_w.astype(np.float32),
        "fc.bias": fc_b.astype(np.float32),
    }
