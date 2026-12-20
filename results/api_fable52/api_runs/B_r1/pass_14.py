# weights_zeroshot.py
import numpy as np
import math

def make_weights():
    """Return {name: array} with exactly the shapes above."""
    # ---------------- conv1 (unchanged from pass 1) ----------------
    b5 = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
    G = np.outer(b5, b5)                              # 5x5 binomial blur, sum 1
    knots = [0.0, 0.06, 0.16, 0.26, 0.36, 0.46, 0.58, 0.72]

    w1 = np.zeros((16, 1, 5, 5), dtype=np.float64)
    b1 = np.zeros(16, dtype=np.float64)

    for i in range(8):
        w1[i, 0] = G
        b1[i] = -knots[i]

    d = np.array([-1.0, -2.0, 0.0, 2.0, 1.0]) / 3.0
    w1[8, 0] = np.outer(b5, d)        # brighter to the right
    w1[9, 0] = -np.outer(b5, d)       # brighter to the left
    w1[10, 0] = np.outer(d, b5)       # brighter below
    w1[11, 0] = -np.outer(d, b5)      # brighter above
    b1[8:12] = -0.01

    b3 = np.array([1.0, 2.0, 1.0]) / 4.0
    g3 = np.zeros((5, 5))
    g3[1:4, 1:4] = np.outer(b3, b3)
    dog = 2.0 * (g3 - G)
    w1[12, 0] = dog                   # small bright detail
    w1[13, 0] = -dog                  # small dark detail
    b1[12:14] = -0.01

    r = np.array([-1.0, 0.0, 2.0, 0.0, -1.0]) / 2.0
    w1[14, 0] = np.outer(r, b5)       # horizontal bright line
    w1[15, 0] = np.outer(b5, r)       # vertical bright line
    b1[14:16] = -0.01

    # ---------------- conv2 (channels 28-29 redefined; rest as pass 13) ----------------
    w2 = np.zeros((32, 16, 3, 3), dtype=np.float64)
    b2 = np.zeros(32, dtype=np.float64)

    def ct(o, c, v):
        w2[o, c, 1, 1] += v

    ct(0, 0, -1.0 / knots[1])
    b2[0] = 1.0
    for i in range(1, 7):
        up = 1.0 / (knots[i] - knots[i - 1])
        dn = 1.0 / (knots[i + 1] - knots[i])
        ct(i, i - 1, up)
        ct(i, i, -(up + dn))
        ct(i, i + 1, dn)
    s7 = 1.0 / (knots[7] - knots[6])
    ct(7, 6, s7)
    ct(7, 7, -s7)

    for c in (8, 9, 10, 11):
        ct(8, c, 1.0)                 # 8: fine edge sum above 0.03
    b2[8] = -0.03
    for c in (8, 9, 10, 11):
        ct(9, c, 1.0)                 # 9: fine edge sum above 0.20
    b2[9] = -0.20
    # 10..13: orientation-specific capped edges (tested in pass 12; zero fc weight)
    #   10 - 11 = vertical-border edges (brighter right/left), above 0.015, capped at 0.085
    #   12 - 13 = rib-direction edges (brighter below/above), above 0.015, capped at 0.085
    ct(10, 8, 1.0);  ct(10, 9, 1.0);   b2[10] = -0.015
    ct(11, 8, 1.0);  ct(11, 9, 1.0);   b2[11] = -0.10
    ct(12, 10, 1.0); ct(12, 11, 1.0);  b2[12] = -0.015
    ct(13, 10, 1.0); ct(13, 11, 1.0);  b2[13] = -0.10
    for k, c in enumerate((12, 13, 14, 15)):
        ct(14 + k, c, 1.0)
        b2[14 + k] = -0.01
    for c in (8, 9, 10, 11):
        ct(18, c, 1.0)
    ct(18, 5, -4.0)
    b2[18] = -0.03
    # 19: fine edge sum above 0.11 (tight cap, tested in pass 13; zero fc weight)
    for c in (8, 9, 10, 11):
        ct(19, c, 1.0)
    b2[19] = -0.11
    ct(20, 3, 1.0 / (knots[4] - knots[3]))
    ct(20, 4, -1.0 / (knots[4] - knots[3]))
    ct(20, 6, -1.0 / (knots[7] - knots[6]))
    ct(20, 7, 1.0 / (knots[7] - knots[6]))
    for c in (8, 9, 10, 11):
        ct(20, c, -6.0)
    # 21: pure mid-grey indicator (tested alone in pass 5; zero fc weight)
    ct(21, 4, 1.0 / (knots[5] - knots[4]))
    ct(21, 5, -1.0 / (knots[5] - knots[4]))
    ct(21, 6, -1.0 / (knots[7] - knots[6]))
    ct(21, 7, 1.0 / (knots[7] - knots[6]))
    # 22..25: coarse-scale gradients of blurred brightness (tested in passes 8 and 10;
    #     no gain over the backbone, so zero fc weight)
    w2[22, 0, :, 2] = b3;   w2[22, 0, :, 0] = -b3;  b2[22] = -0.02   # brighter to the right
    w2[23, 0, :, 0] = b3;   w2[23, 0, :, 2] = -b3;  b2[23] = -0.02   # brighter to the left
    w2[24, 0, 2, :] = b3;   w2[24, 0, 0, :] = -b3;  b2[24] = -0.02   # brighter below
    w2[25, 0, 0, :] = b3;   w2[25, 0, 2, :] = -b3;  b2[25] = -0.02   # brighter above
    ct(26, 12, 1.0)
    ct(26, 13, 1.0)
    ct(26, 0, 3.0)
    ct(26, 3, -3.0)
    ct(26, 6, -3.0)
    b2[26] = -0.02 - 3.0 * knots[3]
    ct(27, 0, 1.0)                    # plain blurred brightness
    # 28..29 (NEW in pass 14): higher noise floor, same cap width
    #   28 = fine edge sum above 0.08
    #   29 = fine edge sum above 0.25
    #   28 - 29 = min(relu(E - 0.08), 0.17)
    for c in (8, 9, 10, 11):
        ct(28, c, 1.0)
    b2[28] = -0.08
    for c in (8, 9, 10, 11):
        ct(29, c, 1.0)
    b2[29] = -0.25
    w2[30, 0, :, :] = 1.0 / 8.0
    w2[30, 0, 1, 1] = -1.0
    b2[30] = -0.01
    ct(31, 0, 8.0)
    b2[31] = -8.0 * 0.88

    # ---------------- fc: PASS 14 ----------------
    # F_h = fine edge strength with a higher floor = ch28 - ch29 = min(relu(E - 0.08), 0.17)
    # logit = -40 * (central-four-cell mean F_h - 0.055); all other channels zero.
    C = np.array([[0.0, 0.0, 0.0, 0.0],
                  [0.0, 1.0, 1.0, 0.0],
                  [0.0, 0.8, 0.8, 0.0],
                  [0.0, 0.0, 0.0, 0.0]])
    Cn = C / C.sum()

    fc = np.zeros((32, 4, 4), dtype=np.float64)
    gain = 40.0
    centre = 0.055
    fc[28] = -gain * Cn
    fc[29] = gain * Cn

    fc_w = fc.reshape(1, 512)
    fc_b = np.array([gain * centre], dtype=np.float64)

    return {
        "conv1.weight": w1.astype(np.float32),
        "conv1.bias": b1.astype(np.float32),
        "conv2.weight": w2.astype(np.float32),
        "conv2.bias": b2.astype(np.float32),
        "fc.weight": fc_w.astype(np.float32),
        "fc.bias": fc_b.astype(np.float32),
    }
