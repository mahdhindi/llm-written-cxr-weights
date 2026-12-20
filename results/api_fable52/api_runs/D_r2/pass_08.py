# weights_examples_practice_v8.py  (v5 crispness base + lung-darkness term f(P) at small weight 0.3)
import numpy as np
import math

def make_weights():
    # ---------- conv1 (unchanged from v1) ----------
    b = np.array([1.0, 4.0, 6.0, 4.0, 1.0])
    G = np.outer(b, b) / 256.0                      # 5x5 binomial blur, sum 1
    d = np.array([-1.0, -2.0, 0.0, 2.0, 1.0])
    Dy = np.outer(d, b) / 48.0                      # vertical derivative, smoothed along columns
    Dx = Dy.T.copy()                                # horizontal derivative

    w1 = np.zeros((16, 1, 5, 5)); b1 = np.zeros(16)
    M, INV, BLK, YP, YN, XP, XN = 0, 1, 2, 3, 4, 5, 6
    w1[M, 0] = G                                    # m          -> pooled: local max of m
    w1[INV, 0] = -G; b1[INV] = 1.0                  # 1 - m      -> pooled: 1 - local min of m
    w1[BLK, 0] = -G; b1[BLK] = 0.06                 # relu(0.06 - m): true black (padding / air)
    w1[YP, 0] = Dy;  w1[YN, 0] = -Dy                # rib edges, both polarities
    w1[XP, 0] = Dx;  w1[XN, 0] = -Dx                # vertical edges, both polarities

    # ---------- conv2 (same as v1..v5; coverage channels of v7 removed) ----------
    w2 = np.zeros((32, 16, 3, 3)); b2 = np.zeros(32)

    # 0: BLACK indicator (not used by fc)
    w2[0, M, 1, 1] = -1.0 / 0.06; b2[0] = 1.0

    # 1,2,3: D_t = relu(t - min m), zeroed next to true black
    for ch, t in ((1, 0.25), (2, 0.45), (3, 0.65)):
        w2[ch, INV, 1, 1] = 1.0
        b2[ch] = -(1.0 - t)
        w2[ch, BLK, :, :] = -15.0

    # 4,5: local contrast amplitude, low / high threshold, interior only
    for ch, thr in ((4, 0.2), (5, 1.2)):
        w2[ch, M, 1, 1] = 4.0
        w2[ch, INV, 1, 1] = 4.0
        b2[ch] = -4.0 - thr
        w2[ch, BLK, :, :] = -60.0

    # 6,7: rib-edge energy, low / high threshold, interior only
    for ch, thr in ((6, 0.3), (7, 1.3)):
        w2[ch, YP, 1, 1] = 4.0
        w2[ch, YN, 1, 1] = 4.0
        b2[ch] = -thr
        w2[ch, BLK, :, :] = -60.0

    # 8,9: vertical-edge energy, low / high threshold, interior only
    for ch, thr in ((8, 0.3), (9, 1.3)):
        w2[ch, XP, 1, 1] = 4.0
        w2[ch, XN, 1, 1] = 4.0
        b2[ch] = -thr
        w2[ch, BLK, :, :] = -60.0

    # ---------- fc ----------
    Lw = np.array([[0.0, 0.0, 0.0, 0.0],
                   [0.5, 1.0, 1.0, 0.5],
                   [0.5, 1.0, 1.0, 0.5],
                   [0.0, 0.0, 0.0, 0.0]])

    k = 3.0
    fc = np.zeros((32, 4, 4))
    # crispness amplitude terms (same as v4/v5): crisp = normal
    fc[4] = -1.0 * k * Lw; fc[5] = 1.0 * k * Lw
    fc[6] = -0.5 * k * Lw; fc[7] = 0.5 * k * Lw
    fc[8] = -0.5 * k * Lw; fc[9] = 0.5 * k * Lw

    # NEW in this pass: lung-darkness term at small weight.
    # f(P) = 5*D65 - 15*D45 + 10*D25 : -1 for aerated lung, +1 for hazy lung, 0 for bright tissue
    a = 0.3
    fc[3] = a * 5.0 * Lw
    fc[2] = -a * 15.0 * Lw
    fc[1] = a * 10.0 * Lw

    # v5 bias 4.7, +0.3 threshold shift noted in pass 5, -0.1 for the mean of the new term
    fc_bias = np.array([4.9])

    return {
        "conv1.weight": w1.astype(np.float32),
        "conv1.bias": b1.astype(np.float32),
        "conv2.weight": w2.astype(np.float32),
        "conv2.bias": b2.astype(np.float32),
        "fc.weight": fc.reshape(1, 512).astype(np.float32),
        "fc.bias": fc_bias.astype(np.float32),
    }
