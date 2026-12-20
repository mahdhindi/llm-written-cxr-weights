# weights_zeroshot.py
import numpy as np
import math

def make_weights():
    # ---------------- conv1 ----------------
    g = np.array([1, 4, 6, 4, 1], dtype=np.float64) / 16.0      # binomial smoothing
    d = np.array([-1, -2, 0, 2, 1], dtype=np.float64) / 8.0     # derivative (unit ramp -> 1)
    g3 = np.array([0, 1, 2, 1, 0], dtype=np.float64) / 4.0      # narrower smoothing
    G = np.outer(g, g)
    G3 = np.outer(g3, g3)
    r2 = g3 - g                                                  # [-1,0,2,0,-1]/16 ridge profile
    DX = np.outer(g, d)                                          # + when right side brighter
    DY = np.outer(d, g)                                          # + when lower side brighter

    c1w = np.zeros((16, 1, 5, 5), dtype=np.float64)
    c1b = np.zeros(16, dtype=np.float64)

    c1w[0, 0] = G;  c1b[0] = 0.0            # m
    c1w[1, 0] = -G; c1b[1] = 0.10           # relu(0.10 - m)
    c1w[2, 0] = G;  c1b[2] = -0.28          # relu(m - 0.28)
    c1w[3, 0] = -G; c1b[3] = 0.28           # relu(0.28 - m)
    c1w[4, 0] = G;  c1b[4] = -0.44          # relu(m - 0.44)
    c1w[5, 0] = -G; c1b[5] = 0.44           # relu(0.44 - m)
    c1w[6, 0] = G;  c1b[6] = -0.60          # relu(m - 0.60)
    c1w[7, 0] = -G; c1b[7] = 0.60           # relu(0.60 - m)
    c1w[8, 0] = 8.0 * DX;   c1b[8] = -0.10  # dark-left -> bright-right   (USED in the final score)
    c1w[9, 0] = -8.0 * DX;  c1b[9] = -0.10  # bright-left -> dark-right   (USED in the final score)
    c1w[10, 0] = 8.0 * DY;  c1b[10] = -0.10 # dark-above -> bright-below
    c1w[11, 0] = -8.0 * DY; c1b[11] = -0.10 # bright-above -> dark-below
    c1w[12, 0] = 16.0 * (G3 - G);  c1b[12] = -0.05   # bright fine spot/line
    c1w[13, 0] = -16.0 * (G3 - G); c1b[13] = -0.05   # dark fine spot/line
    c1w[14, 0] = 16.0 * np.outer(r2, g); c1b[14] = -0.05  # bright horizontal ridge (rib)
    c1w[15, 0] = 16.0 * np.outer(g, r2); c1b[15] = -0.05  # bright vertical ridge

    # ---------------- conv2 ----------------
    S = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float64) / 16.0
    ONES = np.ones((3, 3), dtype=np.float64)
    V = np.zeros((3, 3)); V[:, 1] = [0.25, 0.5, 0.25]     # along a vertical edge
    H = np.zeros((3, 3)); H[1, :] = [0.25, 0.5, 0.25]     # along a horizontal edge
    C = np.zeros((3, 3)); C[1, 1] = 1.0
    L = np.zeros((3, 3)); L[1, 0] = 1.0
    R = np.zeros((3, 3)); R[1, 2] = 1.0
    T = np.zeros((3, 3)); T[0, 1] = 1.0
    B = np.zeros((3, 3)); B[2, 1] = 1.0

    c2w = np.zeros((32, 16, 3, 3), dtype=np.float64)
    c2b = np.zeros(32, dtype=np.float64)

    # intensity-band maps (no weight in the final layer: failed or never used)
    c2w[0, 0] = -16.0 * S; c2b[0] = 1.0                              # black
    c2w[1, 1] = -12.0 * S; c2w[1, 2] = -10.0 * S; c2b[1] = 1.0       # deep air 0.10-0.28
    c2w[2, 3] = -10.0 * S; c2w[2, 4] = -10.0 * S; c2b[2] = 1.0       # light air 0.28-0.44
    c2w[3, 5] = -10.0 * S; c2w[3, 6] = -10.0 * S; c2b[3] = 1.0       # soft tissue / haze 0.44-0.60
    c2w[4, 7] = -10.0 * S; c2b[4] = 1.0                              # dense > 0.60
    c2w[5, 1] = -12.0 * S; c2w[5, 4] = -10.0 * S; c2b[5] = 1.0       # any air 0.10-0.44
    c2w[6, 1] = -12.0 * ONES; c2w[6, 4] = -4.0 * ONES; c2b[6] = 1.0  # solid air patch
    c2w[7, 0] = S                                                    # brightness
    c2w[27, 1] = -12.0 * S; c2w[27, 6] = -10.0 * S; c2b[27] = 1.0    # lenient air 0.10-0.60

    # raw edges (channels 8 and 9 are the only ones USED in the final score)
    c2w[8, 8] = V
    c2w[9, 9] = V
    c2w[10, 10] = H
    c2w[11, 11] = H

    # sharp border of aerated lung, gated by intensity (no weight: replaced by raw edges)
    c2w[12, 8] = C;  c2w[12, 4] = -6.0 * L; c2w[12, 1] = -20.0 * L   # air on the left
    c2w[13, 9] = C;  c2w[13, 4] = -6.0 * R; c2w[13, 1] = -20.0 * R   # air on the right
    c2w[14, 10] = C; c2w[14, 4] = -6.0 * T; c2w[14, 1] = -20.0 * T   # air above
    c2w[15, 11] = C; c2w[15, 4] = -6.0 * B; c2w[15, 1] = -20.0 * B   # air below

    # texture (no weight: redundant with edges)
    c2w[16, 12] = S                                                  # fine bright detail, ungated
    c2w[17, 13] = S
    c2w[18, 14] = C; c2w[18, 6] = -4.0 * S; c2w[18, 1] = -12.0 * S   # rib ridge over lung
    c2w[19, 15] = C; c2w[19, 6] = -4.0 * S; c2w[19, 1] = -12.0 * S   # vertical ridge over lung
    c2w[20, 12] = C; c2w[20, 6] = -4.0 * S; c2w[20, 1] = -12.0 * S   # fine bright detail over lung
    c2w[21, 14] = S                                                  # rib ridge, ungated
    c2w[22, 15] = S

    # coarse gradients of brightness (no weight: never tested)
    q = np.array([0.25, 0.5, 0.25])
    c2w[23, 0][:, 2] = q;  c2w[23, 0][:, 0] = -q; c2b[23] = -0.10
    c2w[24, 0][:, 2] = -q; c2w[24, 0][:, 0] = q;  c2b[24] = -0.10
    c2w[25, 0][2, :] = q;  c2w[25, 0][0, :] = -q; c2b[25] = -0.10
    c2w[26, 0][2, :] = -q; c2w[26, 0][0, :] = q;  c2b[26] = -0.10
    # channels 28-31 unused (zero)

    # ---------------- fc ----------------
    fc = np.zeros((32, 4, 4), dtype=np.float64)   # [channel, row, col]
    lung_rows = [1, 2]
    lateral = [0, 3]
    medial = [1, 2]

    # FINAL: identical to passes 14, 15 and 16 (AUROC 0.897, 0.899, 0.899 on the three practice segments)
    W_AER = 0.0     # aeration bands (dropped: 0.558 alone in pass 2)
    W_BORD = 0.0    # gated sharp-border family (replaced by raw edges after the paired test in pass 9)
    W_TEX = 0.0     # gated texture family (not kept: no paired gain over border in pass 6)
    W_CON = 0.0     # lateral-minus-medial brightness contrast (dropped: 0.414 alone in pass 7)
    W_RAWH = 3.0    # raw horizontal-gradient edges, channels 8 and 9: the whole final score
    W_RAWV = 0.0    # raw vertical-gradient edges, channels 10 and 11 (not kept: lowered the paired score in passes 9, 13 vs 15, 14 and in pass 17)
    W_DET = 0.0     # ungated fine detail (not kept: no paired gain over raw edges in pass 11)

    for r in lung_rows:
        for c in range(4):
            fc[1, r, c] = -1.0 * W_AER
            fc[2, r, c] = -0.6 * W_AER
        for c in lateral:
            fc[3, r, c] = 0.4 * W_AER
            fc[4, r, c] = 0.3 * W_AER
            fc[7, r, c] = W_CON
        for c in medial:
            fc[3, r, c] = 0.2 * W_AER
            fc[7, r, c] = -W_CON
        for c in [1, 2, 3]:
            fc[12, r, c] = -W_BORD
            fc[8, r, c] = -W_RAWH       # dark-left -> bright-right, kept off column 0 (frame / side-bar edge)
        for c in [0, 1, 2]:
            fc[13, r, c] = -W_BORD
            fc[9, r, c] = -W_RAWH       # bright-left -> dark-right, kept off column 3 (frame / side-bar edge)
        for c in range(4):
            fc[14, r, c] = -W_BORD
            fc[15, r, c] = -W_BORD
            fc[10, r, c] = -W_RAWV
            fc[11, r, c] = -W_RAWV
            fc[18, r, c] = -W_TEX
            fc[20, r, c] = -W_TEX
            fc[16, r, c] = -W_DET
            fc[21, r, c] = -W_DET

    # bias from aggregate class figures only; practice sens 0.875-0.91, spec 0.62-0.72 in passes 14-16
    fc_b = np.array([3.3], dtype=np.float64)

    return {
        "conv1.weight": c1w.astype(np.float32),
        "conv1.bias": c1b.astype(np.float32),
        "conv2.weight": c2w.astype(np.float32),
        "conv2.bias": c2b.astype(np.float32),
        "fc.weight": fc.reshape(1, 512).astype(np.float32),
        "fc.bias": fc_b.astype(np.float32),
    }
