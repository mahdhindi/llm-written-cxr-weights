# weights_examples.py
import numpy as np
import math


def make_weights():
    """Return {name: array} with exactly the shapes required by WrittenCNN."""

    # ------------------------------------------------------------------
    # conv1 : [16, 1, 5, 5], stride 2, padding 2
    # ------------------------------------------------------------------
    b = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0       # binomial smoothing
    B = np.outer(b, b)                                   # 5x5 blur, sums to 1
    d = np.array([-1.0, -2.0, 0.0, 2.0, 1.0]) / 3.0      # derivative; a step of height c gives ~c

    Gx = np.outer(b, d)      # positive when brighter to the RIGHT (dark-left / bright-right)
    Gy = np.outer(d, b)      # positive when brighter BELOW       (dark-above / bright-below)
    s = 1.0 / math.sqrt(2.0)
    D1 = (Gx + Gy) * s       # diagonal gradient (towards lower-right)
    D2 = (Gx - Gy) * s       # diagonal gradient (towards upper-right)

    w1 = np.zeros((16, 1, 5, 5), dtype=np.float64)
    b1 = np.zeros(16, dtype=np.float64)

    # 0: local mean brightness m
    w1[0, 0] = B
    b1[0] = 0.0
    # 1,2,3: darkness below 0.36 / 0.44 / 0.56
    w1[1, 0] = -B
    b1[1] = 0.36
    w1[2, 0] = -B
    b1[2] = 0.44
    w1[3, 0] = -B
    b1[3] = 0.56
    # 4: pure black (padding) detector: relu(1 - m/0.06)
    w1[4, 0] = -B / 0.06
    b1[4] = 1.0
    # 5: constant 1 (lets conv2 see the image border through its zero padding)
    w1[5, 0] = 0.0
    b1[5] = 1.0
    # 6,7: very bright tissue
    w1[6, 0] = B
    b1[6] = -0.74
    w1[7, 0] = B
    b1[7] = -0.86
    # 8..15: oriented edges, 4 orientations x 2 polarities
    w1[8, 0] = Gx        # dark-left / bright-right
    w1[9, 0] = -Gx       # bright-left / dark-right
    w1[10, 0] = Gy       # dark-above / bright-below
    w1[11, 0] = -Gy      # bright-above / dark-below
    w1[12, 0] = D1
    w1[13, 0] = -D1
    w1[14, 0] = D2
    w1[15, 0] = -D2

    # ------------------------------------------------------------------
    # conv2 : [32, 16, 3, 3], stride 1, padding 1
    # ------------------------------------------------------------------
    w2 = np.zeros((32, 16, 3, 3), dtype=np.float64)
    b2 = np.zeros(32, dtype=np.float64)

    EDGE_CH = [8, 9, 10, 11, 12, 13, 14, 15]
    INV = 1.0 / 2.5          # sum of the eight edge channels / 2.5 ~ gradient magnitude

    def gate(k):
        # suppress next to black padding and on the outermost ring of the map
        w2[k, 4, :, :] -= 2.0          # black detector anywhere in the 3x3
        w2[k, 5, :, :] += 1.0          # constant channel: 3x3 sum is 9 inside, <9 at border
        b2[k] -= 9.0

    # 0: DARK36  (aerated lung)
    w2[0, 1, 1, 1] = 1.0
    # 1: DARK44  (softer version)
    w2[1, 2, 1, 1] = 1.0
    # 2: HAZE = relu(mean3x3(D56) - 2*mean3x3(D44)): mid-grey lung, ribs do not trigger it
    w2[2, 3, :, :] = 1.0 / 9.0
    w2[2, 2, :, :] = -2.0 / 9.0
    # 3: SOLID = relu(0.10 - mean3x3(D56)): no dark gap at all
    w2[3, 3, :, :] = -1.0 / 9.0
    b2[3] = 0.10
    # 4: EDGE = relu(edge_sum/2.5 - 0.03)
    for c in EDGE_CH:
        w2[4, c, 1, 1] = INV
    b2[4] = -0.03
    # 5: EDGEG = EDGE, gated (for lateral cells)
    for c in EDGE_CH:
        w2[5, c, 1, 1] = INV
    b2[5] = -0.03
    gate(5)
    # 6: CONJ = relu(2*edge + D36 - 0.24), gated (for lateral cells)
    for c in EDGE_CH:
        w2[6, c, 1, 1] = 2.0 * INV
    w2[6, 1, 1, 1] = 1.0
    b2[6] = -0.24
    gate(6)
    # 7: RHB = vertical run of dark-left/bright-right edges, minus horizontal-edge energy, gated
    w2[7, 8, :, 1] = 1.0 / 3.0
    w2[7, 10, :, 1] = -0.5 / 3.0
    w2[7, 11, :, 1] = -0.5 / 3.0
    b2[7] = -0.04
    gate(7)
    # 8: LHB = vertical run of bright-left/dark-right edges, minus horizontal-edge energy, gated
    w2[8, 9, :, 1] = 1.0 / 3.0
    w2[8, 10, :, 1] = -0.5 / 3.0
    w2[8, 11, :, 1] = -0.5 / 3.0
    b2[8] = -0.04
    gate(8)
    # 9: DIA = horizontal run of dark-above/bright-below edges, minus vertical-edge energy, gated
    w2[9, 10, 1, :] = 1.0 / 3.0
    w2[9, 8, 1, :] = -0.5 / 3.0
    w2[9, 9, 1, :] = -0.5 / 3.0
    b2[9] = -0.04
    gate(9)
    # 10: JAW = relu(B74 - B86), saturates at 0.12
    w2[10, 6, 1, 1] = 1.0
    w2[10, 7, 1, 1] = -1.0
    # 11: CONJc = relu(2*edge + D36 - 0.24), ungated (central cells)
    for c in EDGE_CH:
        w2[11, c, 1, 1] = 2.0 * INV
    w2[11, 1, 1, 1] = 1.0
    b2[11] = -0.24
    # 12: EDGE2 = relu(edge_sum/2.5 - 0.09): strong edges only
    for c in EDGE_CH:
        w2[12, c, 1, 1] = INV
    b2[12] = -0.09
    # 13: BRIGHT = local brightness (exposure reference)
    w2[13, 0, 1, 1] = 1.0
    # channels 14..31 stay zero

    # ------------------------------------------------------------------
    # fc : [1, 512], index = channel*16 + row*4 + col
    # ------------------------------------------------------------------
    F = np.zeros((32, 4, 4), dtype=np.float64)
    central = [(1, 1), (1, 2), (2, 1), (2, 2)]

    # dark, aerated lung -> normal
    F[0, 1, 1] = -6.5
    F[0, 1, 2] = -6.5
    F[0, 2, 1] = -7.0      # right lower zone: not covered by the heart
    F[0, 2, 2] = -6.0      # left lower zone: partly heart
    for (r, c) in central:
        F[1, r, c] = -2.5      # DARK44
        F[2, r, c] = 7.0       # HAZE
        F[4, r, c] = -5.0      # EDGE
        F[12, r, c] = -3.0     # EDGE2
        F[11, r, c] = -2.0     # CONJc
        F[13, r, c] = -1.5     # BRIGHT (exposure reference)

    # SOLID: highest where the heart is not
    F[3, 1, 1] = 6.0
    F[3, 1, 2] = 5.0
    F[3, 2, 1] = 4.0
    F[3, 2, 2] = 2.0

    # heart borders: sharp border -> normal (no silhouette sign)
    F[7, 1, 1] = -6.0
    F[7, 2, 1] = -6.0
    F[8, 1, 2] = -5.0
    F[8, 2, 2] = -6.0

    # lateral cells (rows 1-2, cols 0 and 3)
    for r in (1, 2):
        for c in (0, 3):
            F[6, r, c] = -2.5      # CONJ (gated)
            F[5, r, c] = -1.0      # EDGEG (gated)
        F[8, r, 0] = -4.0          # right chest wall: bright-left / dark-right
        F[7, r, 3] = -4.0          # left chest wall: dark-left / bright-right

    # diaphragm / upper rib edges
    for c in range(4):
        F[9, 2, c] = -3.0
        F[9, 3, c] = -2.0

    # chin / mandible cue, top centre only, bounded by the 0.12 clip
    F[10, 0, 1] = -20.0
    F[10, 0, 2] = -20.0

    SCALE = 0.6
    fc_w = (F * SCALE).reshape(1, 512)
    fc_b = np.array([4.3], dtype=np.float64)

    return {
        "conv1.weight": w1.astype(np.float32),
        "conv1.bias": b1.astype(np.float32),
        "conv2.weight": w2.astype(np.float32),
        "conv2.bias": b2.astype(np.float32),
        "fc.weight": fc_w.astype(np.float32),
        "fc.bias": fc_b.astype(np.float32),
    }
