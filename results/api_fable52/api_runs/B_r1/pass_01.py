# weights_zeroshot.py
import numpy as np
import math

def make_weights():
    """Return {name: array} with exactly the shapes above."""
    # ---------------- conv1 ----------------
    b5 = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
    G = np.outer(b5, b5)                              # 5x5 binomial blur, sum 1
    knots = [0.0, 0.06, 0.16, 0.26, 0.36, 0.46, 0.58, 0.72]

    w1 = np.zeros((16, 1, 5, 5), dtype=np.float64)
    b1 = np.zeros(16, dtype=np.float64)

    # 0..7: relu(blur - knot)
    for i in range(8):
        w1[i, 0] = G
        b1[i] = -knots[i]

    # 8..11: oriented edges (step of height h -> response ~h)
    d = np.array([-1.0, -2.0, 0.0, 2.0, 1.0]) / 3.0
    w1[8, 0] = np.outer(b5, d)        # brighter to the right
    w1[9, 0] = -np.outer(b5, d)       # brighter to the left
    w1[10, 0] = np.outer(d, b5)       # brighter below
    w1[11, 0] = -np.outer(d, b5)      # brighter above
    b1[8:12] = -0.01

    # 12..13: centre-surround (difference of blurs)
    b3 = np.array([1.0, 2.0, 1.0]) / 4.0
    g3 = np.zeros((5, 5))
    g3[1:4, 1:4] = np.outer(b3, b3)
    dog = 2.0 * (g3 - G)
    w1[12, 0] = dog                   # small bright detail
    w1[13, 0] = -dog                  # small dark detail
    b1[12:14] = -0.01

    # 14..15: thin bright lines
    r = np.array([-1.0, 0.0, 2.0, 0.0, -1.0]) / 2.0
    w1[14, 0] = np.outer(r, b5)       # horizontal bright line
    w1[15, 0] = np.outer(b5, r)       # vertical bright line
    b1[14:16] = -0.01

    # ---------------- conv2 ----------------
    w2 = np.zeros((32, 16, 3, 3), dtype=np.float64)
    b2 = np.zeros(32, dtype=np.float64)

    def ct(o, c, v):
        w2[o, c, 1, 1] += v

    # 0: black indicator relu(1 - x/0.06)
    ct(0, 0, -1.0 / knots[1])
    b2[0] = 1.0
    # 1..6: tent functions peaking at knots[i]
    for i in range(1, 7):
        up = 1.0 / (knots[i] - knots[i - 1])
        dn = 1.0 / (knots[i + 1] - knots[i])
        ct(i, i - 1, up)
        ct(i, i, -(up + dn))
        ct(i, i + 1, dn)
    # 7: bright, ramps 0.58 -> 0.72 then saturates at 1
    s7 = 1.0 / (knots[7] - knots[6])
    ct(7, 6, s7)
    ct(7, 7, -s7)

    # 8: edge strength above noise floor
    for c in (8, 9, 10, 11):
        ct(8, c, 1.0)
    b2[8] = -0.03
    # 9: strong edges only
    for c in (8, 9, 10, 11):
        ct(9, c, 1.0)
    b2[9] = -0.20
    # 10..13: single-polarity edges
    for k, c in enumerate((8, 9, 10, 11)):
        ct(10 + k, c, 1.0)
        b2[10 + k] = -0.02
    # 14..17: fine detail and lines
    for k, c in enumerate((12, 13, 14, 15)):
        ct(14 + k, c, 1.0)
        b2[14 + k] = -0.01
    # 18: edges in a dark setting (suppressed where brightness > 0.46)
    for c in (8, 9, 10, 11):
        ct(18, c, 1.0)
    ct(18, 5, -4.0)
    b2[18] = -0.03
    # 19: edges in a bright setting: E - 4*relu(0.46 - x) - 0.03
    for c in (8, 9, 10, 11):
        ct(19, c, 1.0)
    ct(19, 0, 4.0)
    ct(19, 5, -4.0)
    b2[19] = -0.03 - 4.0 * knots[5]
    # 20: flat mid-grey (trapezoid 0.26..0.36..0.58..0.72) minus 6*edges
    ct(20, 3, 1.0 / (knots[4] - knots[3]))
    ct(20, 4, -1.0 / (knots[4] - knots[3]))
    ct(20, 6, -1.0 / (knots[7] - knots[6]))
    ct(20, 7, 1.0 / (knots[7] - knots[6]))
    for c in (8, 9, 10, 11):
        ct(20, c, -6.0)
    # 21: flat dark (trapezoid 0..0.06..0.26..0.36) minus 6*edges
    ct(21, 0, 1.0 / (knots[1] - knots[0]))
    ct(21, 1, -1.0 / (knots[1] - knots[0]))
    ct(21, 3, -1.0 / (knots[4] - knots[3]))
    ct(21, 4, 1.0 / (knots[4] - knots[3]))
    for c in (8, 9, 10, 11):
        ct(21, c, -6.0)
    # 22..25: blurred borders = coarse brightness change minus sharp-edge response
    w2[22, 0, 1, 2] = 1.0;  w2[22, 0, 1, 0] = -1.0;  w2[22, 8, 1, :] = -1.0;  b2[22] = -0.02
    w2[23, 0, 1, 0] = 1.0;  w2[23, 0, 1, 2] = -1.0;  w2[23, 9, 1, :] = -1.0;  b2[23] = -0.02
    w2[24, 0, 2, 1] = 1.0;  w2[24, 0, 0, 1] = -1.0;  w2[24, 10, :, 1] = -1.0; b2[24] = -0.02
    w2[25, 0, 0, 1] = 1.0;  w2[25, 0, 2, 1] = -1.0;  w2[25, 11, :, 1] = -1.0; b2[25] = -0.02
    # 26: mottled mid-grey: fine detail - 3*relu(0.26-x) - 3*relu(x-0.58) - 0.02
    ct(26, 12, 1.0)
    ct(26, 13, 1.0)
    ct(26, 0, 3.0)
    ct(26, 3, -3.0)
    ct(26, 6, -3.0)
    b2[26] = -0.02 - 3.0 * knots[3]
    # 27: plain brightness
    ct(27, 0, 1.0)
    # 28: horizontal bright lines in a dark setting
    ct(28, 14, 1.0)
    ct(28, 5, -4.0)
    b2[28] = -0.01
    # 29 / 30: coarse centre-surround of brightness (bright / dark blobs)
    w2[29, 0, :, :] = -1.0 / 8.0
    w2[29, 0, 1, 1] = 1.0
    b2[29] = -0.01
    w2[30, 0, :, :] = 1.0 / 8.0
    w2[30, 0, 1, 1] = -1.0
    b2[30] = -0.01
    # 31: near-white
    ct(31, 0, 8.0)
    b2[31] = -8.0 * 0.88

    # ---------------- fc ----------------
    L = np.array([[0.0, 0.3, 0.3, 0.0],
                  [0.6, 1.0, 1.0, 0.6],
                  [0.5, 0.8, 0.8, 0.5],
                  [0.0, 0.0, 0.0, 0.0]])
    C = np.array([[0.0, 0.0, 0.0, 0.0],
                  [0.0, 1.0, 1.0, 0.0],
                  [0.0, 0.8, 0.8, 0.0],
                  [0.0, 0.0, 0.0, 0.0]])
    M = np.array([[0.0, 0.0, 0.0, 0.0],
                  [0.6, 1.0, 1.0, 0.6],
                  [0.5, 0.8, 0.8, 0.5],
                  [0.0, 0.0, 0.0, 0.0]])

    fc = np.zeros((32, 4, 4), dtype=np.float64)
    # brightness histogram: dark (aerated) lung -> normal, mid-grey lung -> pneumonia
    fc[0] = -2.0 * C
    fc[1] = -2.5 * C
    fc[2] = -3.0 * L
    fc[3] = -2.5 * L
    fc[4] = 0.0 * L
    fc[5] = 2.0 * L
    fc[6] = 2.0 * L
    fc[7] = 0.5 * L
    # crisp edges in the lung zones -> normal
    fc[8] = -4.0 * M
    fc[18] = -4.0 * M
    # all other channels: zero weight in this pass

    fc_w = fc.reshape(1, 512)
    fc_b = np.array([3.5], dtype=np.float64)

    return {
        "conv1.weight": w1.astype(np.float32),
        "conv1.bias": b1.astype(np.float32),
        "conv2.weight": w2.astype(np.float32),
        "conv2.bias": b2.astype(np.float32),
        "fc.weight": fc_w.astype(np.float32),
        "fc.bias": fc_b.astype(np.float32),
    }
