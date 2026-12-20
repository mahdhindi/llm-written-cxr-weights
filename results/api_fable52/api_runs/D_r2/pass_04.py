# weights_examples_practice_v4.py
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

    # ---------- conv2 (unchanged from v1) ----------
    w2 = np.zeros((32, 16, 3, 3)); b2 = np.zeros(32)

    # 0: BLACK indicator
    w2[0, M, 1, 1] = -1.0 / 0.06; b2[0] = 1.0

    # 1,2,3: D_t = relu(t - min m), zeroed next to true black
    for ch, t in ((1, 0.25), (2, 0.45), (3, 0.65)):
        w2[ch, INV, 1, 1] = 1.0
        b2[ch] = -(1.0 - t)
        w2[ch, BLK, :, :] = -15.0

    # 4,5: local contrast, low / high threshold, interior only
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

    # ---------- fc : crispness terms only, rescaled x3 and re-centred ----------
    Lw = np.array([[0.0, 0.0, 0.0, 0.0],
                   [0.5, 1.0, 1.0, 0.5],
                   [0.5, 1.0, 1.0, 0.5],
                   [0.0, 0.0, 0.0, 0.0]])

    k = 3.0                                         # output scale (does not change ranking)
    fc = np.zeros((32, 4, 4))
    # saturated contrast / edge terms (low minus high threshold), crisp = normal
    fc[4] = -1.0 * k * Lw; fc[5] = 1.0 * k * Lw
    fc[6] = -0.5 * k * Lw; fc[7] = 0.5 * k * Lw
    fc[8] = -0.5 * k * Lw; fc[9] = 0.5 * k * Lw
    # darkness (1,2,3) and side black (0): zero in this pass

    # new logit = 3 * (pass-3 logit) - 2.2  -> P = 0.5 where pass 3 gave P ~ 0.675
    fc_bias = np.array([k * 2.3 - 2.2])

    return {
        "conv1.weight": w1.astype(np.float32),
        "conv1.bias": b1.astype(np.float32),
        "conv2.weight": w2.astype(np.float32),
        "conv2.bias": b2.astype(np.float32),
        "fc.weight": fc.reshape(1, 512).astype(np.float32),
        "fc.bias": fc_bias.astype(np.float32),
    }
