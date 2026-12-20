# weights_zeroshot.py
import numpy as np
import math


def make_weights():
    # ---------------------------------------------------------------- helpers
    def gauss2d(sigma):
        k = np.zeros((5, 5), dtype=np.float64)
        for i in range(5):
            for j in range(5):
                y, x = i - 2, j - 2
                k[i, j] = math.exp(-(x * x + y * y) / (2.0 * sigma * sigma))
        return k / k.sum()

    def pos_norm(k):
        # scale so that positive lobe sums to 1 (step of height h -> response ~h)
        return k / k[k > 0].sum()

    G = gauss2d(1.2)

    # derivative-of-Gaussian edge kernels
    dy = np.zeros((5, 5), dtype=np.float64)
    dx = np.zeros((5, 5), dtype=np.float64)
    for i in range(5):
        for j in range(5):
            y, x = i - 2, j - 2
            g = math.exp(-(x * x + y * y) / (2.0 * 1.2 * 1.2))
            dy[i, j] = y * g      # positive on lower rows -> "bright below"
            dx[i, j] = x * g      # positive on right cols -> "bright right"
    dy = pos_norm(dy)
    dx = pos_norm(dx)

    # centre-surround (difference of Gaussians), zero-sum
    dog = gauss2d(0.7) - gauss2d(2.0)
    dog = dog - dog.mean()
    dog = pos_norm(dog)

    # ridge kernels (zero-sum along the profile direction)
    prof = [-1.0, 0.5, 1.0, 0.5, -1.0]
    hr = np.zeros((5, 5), dtype=np.float64)   # horizontal bright ridge (rib-like)
    vr = np.zeros((5, 5), dtype=np.float64)   # vertical bright ridge
    for i in range(5):
        for j in range(5):
            hr[i, j] = prof[i] * math.exp(-((j - 2) ** 2) / (2.0 * 1.5 * 1.5))
            vr[i, j] = prof[j] * math.exp(-((i - 2) ** 2) / (2.0 * 1.5 * 1.5))
    hr = pos_norm(hr)
    vr = pos_norm(vr)

    # ---------------------------------------------------------------- conv1
    W1 = np.zeros((16, 1, 5, 5), dtype=np.float64)
    b1 = np.zeros(16, dtype=np.float64)

    T_D_LO, T_D_MID, T_D_HI = 0.30, 0.44, 0.58   # darkness knots
    T_BR, T_VBR = 0.62, 0.80                     # brightness knots
    EDGE_BIAS = -0.02

    W1[0, 0] = G;                 b1[0] = 0.0                    # blur brightness
    W1[1, 0] = -25.0 * G;         b1[1] = 1.0                    # pure black (<0.04)
    W1[2, 0] = -G / T_D_MID;      b1[2] = 1.0                    # darker than 0.44
    W1[3, 0] = -G / T_D_LO;       b1[3] = 1.0                    # darker than 0.30
    W1[4, 0] = G / (1.0 - T_BR);  b1[4] = -T_BR / (1.0 - T_BR)   # brighter than 0.62
    W1[5, 0] = dy;                b1[5] = EDGE_BIAS              # edge, bright below
    W1[6, 0] = -dy;               b1[6] = EDGE_BIAS              # edge, bright above
    W1[7, 0] = dx;                b1[7] = EDGE_BIAS              # edge, bright right
    W1[8, 0] = -dx;               b1[8] = EDGE_BIAS              # edge, bright left
    W1[9, 0] = dog;               b1[9] = -0.01                  # bright blob / line
    W1[10, 0] = -dog;             b1[10] = -0.01                 # dark blob / line
    W1[11, 0] = hr;               b1[11] = -0.01                 # horizontal bright ridge
    W1[12, 0] = vr;               b1[12] = -0.01                 # vertical bright ridge
    W1[13, 0] = -G / T_D_HI;      b1[13] = 1.0                   # darker than 0.58
    W1[14, 0] = -hr;              b1[14] = -0.01                 # horizontal dark ridge
    W1[15, 0] = G / (1.0 - T_VBR); b1[15] = -T_VBR / (1.0 - T_VBR)  # very bright

    # ---------------------------------------------------------------- conv2
    W2 = np.zeros((32, 16, 3, 3), dtype=np.float64)
    b2 = np.zeros(32, dtype=np.float64)

    S = np.ones((3, 3), dtype=np.float64) / 9.0      # 3x3 mean
    ONES = np.ones((3, 3), dtype=np.float64)
    C = np.zeros((3, 3), dtype=np.float64); C[1, 1] = 1.0   # centre tap

    def gate_black(c, strength=1.0):
        # suppress a channel anywhere near pure black (padding bars / background)
        W2[c, 1] += -strength * ONES

    # 0: smoothed brightness
    W2[0, 0] = S
    # 1: solid black area (lightly eroded)
    W2[1, 1] = ONES / 3.0; b2[1] = -2.0
    # 2: aerated lung: darker than 0.44 but not black
    W2[2, 2] = S; W2[2, 1] = -1.5 * S
    # 3: deeply dark lung: darker than 0.30 but not black
    W2[3, 3] = S; W2[3, 1] = -1.5 * S
    # 4: mid-grey "haze" band (0 at ~0.28, 1 on 0.44..0.62, 0 at ~0.78)
    W2[4, 2] = -2.8 * C; W2[4, 4] = -2.4 * C; b2[4] = 1.0
    # 5: bright area
    W2[5, 4] = S
    # 6: very bright area (spare, zero weight in fc)
    W2[6, 15] = S
    # 7: darker than 0.58 but not black
    W2[7, 13] = S; W2[7, 1] = -1.5 * S
    # 8: horizontal-edge energy (both polarities)
    W2[8, 5] = S; W2[8, 6] = S; gate_black(8)
    # 9: vertical-edge energy (both polarities)
    W2[9, 7] = S; W2[9, 8] = S; gate_black(9)
    # 10..13: directed edges
    W2[10, 5] = S; gate_black(10)     # bright below (diaphragm)
    W2[11, 6] = S; gate_black(11)     # bright above
    W2[12, 7] = S; gate_black(12)     # bright right
    W2[13, 8] = S; gate_black(13)     # bright left
    # 14: strong edges only (sharp heart / diaphragm / mediastinal borders)
    K = np.full((3, 3), 0.125, dtype=np.float64); K[1, 1] = 1.0
    for ch in (5, 6, 7, 8):
        W2[14, ch] = K
    gate_black(14); b2[14] = -0.10
    # 15..19: blob / ridge energies
    W2[15, 9] = S; gate_black(15)
    W2[16, 10] = S; gate_black(16)
    W2[17, 11] = S; gate_black(17)    # rib-like horizontal bright ridges
    W2[18, 12] = S; gate_black(18)
    W2[19, 14] = S; gate_black(19)
    # 20: crisp ribs over dark lung (soft AND of horizontal edges and darkness)
    W2[20, 5] = 4.0 * S; W2[20, 6] = 4.0 * S; W2[20, 2] = S
    gate_black(20); b2[20] = -0.5
    # 21: smooth mid-grey (haze band with no edges nearby) = consolidation-like
    W2[21, 2] = -2.8 * C; W2[21, 4] = -2.4 * C
    for ch in (5, 6, 7, 8):
        W2[21, ch] = -6.0 * S
    b2[21] = 1.0

    # ---------------------------------------------------------------- fc
    Wf = np.zeros((32, 4, 4), dtype=np.float64)   # [channel, row, col]

    CL = [(1, 1), (1, 2), (2, 1), (2, 2)]         # central lungs / heart
    CL_R1 = [(1, 1), (1, 2)]
    CL_R2 = [(2, 1), (2, 2)]
    LL = [(1, 0), (1, 3), (2, 0), (2, 3)]         # lateral lung / chest wall
    LL_LEFT = [(1, 0), (2, 0)]
    LL_RIGHT = [(1, 3), (2, 3)]
    TC = [(0, 1), (0, 2)]                         # top centre
    BC = [(3, 1), (3, 2)]                         # bottom centre (abdomen / bar)
    BK = [(3, 0), (3, 3)]                         # bottom corners

    def setw(ch, cells, w):
        for (r, c) in cells:
            Wf[ch, r, c] += w

    # brightness template (zero-sum: lungs positive, abdomen reference negative)
    setw(0, CL, 0.6); setw(0, LL, 0.2); setw(0, BC, -1.2); setw(0, BK, -0.4)
    # black padding bars (thicker in landscape-shaped films)
    setw(1, BC, 2.0); setw(1, BK, 0.5); setw(1, TC, 0.5)
    # aerated dark lung -> normal
    setw(2, CL_R1, -1.5); setw(2, CL_R2, -1.0); setw(2, LL, -0.4)
    setw(3, CL, -1.0); setw(3, LL, -0.3)
    setw(7, CL, -0.5)
    # mid-grey haze in lung zones -> pneumonia
    setw(4, CL, 0.8); setw(4, LL, 0.2)
    setw(21, CL, 0.6)
    # bright (dense) area in central zones -> slight pneumonia
    setw(5, CL, 0.3)
    # edge energy / sharp borders -> normal
    setw(8, CL, -2.0); setw(8, LL, -1.0)
    setw(9, CL, -2.0)
    setw(10, CL_R2, -2.0); setw(10, [(2, 0), (2, 3)], -1.0)   # diaphragm
    setw(12, LL_RIGHT, -2.0); setw(12, [(1, 1), (2, 1)], -1.0)  # bright-right borders
    setw(13, LL_LEFT, -2.0); setw(13, [(1, 2), (2, 2)], -1.0)   # bright-left borders
    setw(14, CL, -5.0)
    setw(17, CL, -1.5)
    setw(20, CL, -2.0); setw(20, LL, -0.7)

    fc_w = Wf.reshape(1, 512)
    fc_b = np.array([-2.0], dtype=np.float64)

    return {
        "conv1.weight": W1.astype(np.float32),
        "conv1.bias": b1.astype(np.float32),
        "conv2.weight": W2.astype(np.float32),
        "conv2.bias": b2.astype(np.float32),
        "fc.weight": fc_w.astype(np.float32),
        "fc.bias": fc_b.astype(np.float32),
    }
