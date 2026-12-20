# weights_examples_practice_v11.py  (v5 crispness base, original mask + "solid bright tissue" film reference)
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

    # ---------- conv2 ----------
    w2 = np.zeros((32, 16, 3, 3)); b2 = np.zeros(32)

    # 0: BLACK indicator (not used by fc)
    w2[0, M, 1, 1] = -1.0 / 0.06; b2[0] = 1.0

    # 1,2,3: D_t = relu(t - min m), zeroed next to true black (not used by fc)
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

    # 12,13 (NEW): solid bright tissue. (ch12 - ch13) = clamp(5*(min m - 0.55), 0, 1):
    # 0 where the local minimum is below 0.55, 1 where it is above 0.75.
    # INV (pooled) = 1 - local min of m, so 5*(min m - 0.55) = 2.25 - 5*INV.
    w2[12, INV, 1, 1] = -5.0; b2[12] = 2.25
    w2[13, INV, 1, 1] = -5.0; b2[13] = 1.25

    # ---------- fc ----------
    Lw = np.array([[0.0, 0.0, 0.0, 0.0],
                   [0.5, 1.0, 1.0, 0.5],
                   [0.5, 1.0, 1.0, 0.5],
                   [0.0, 0.0, 0.0, 0.0]])
    Cw = np.array([[0.0, 0.0, 0.0, 0.0],
                   [0.0, 1.0, 1.0, 0.0],
                   [0.0, 1.0, 1.0, 0.0],
                   [0.0, 0.0, 0.0, 0.0]])

    k = 3.0
    fc = np.zeros((32, 4, 4))
    # crispness amplitude terms (same as v4/v5): crisp = normal
    fc[4] = -1.0 * k * Lw; fc[5] = 1.0 * k * Lw
    fc[6] = -0.5 * k * Lw; fc[7] = 0.5 * k * Lw
    fc[8] = -0.5 * k * Lw; fc[9] = 0.5 * k * Lw

    # NEW: film-contrast reference, central cells only.
    # Positive sign: a bright solid mediastinum means a high-contrast film (expect crisp lungs),
    # and extra solid bright area is itself consistent with consolidation.
    r = 1.0
    fc[12] = r * Cw; fc[13] = -r * Cw

    # base bias 5.0 (4.7 + the 0.3 shift from pass 5), minus a guessed mean of 1.2 for the new term
    fc_bias = np.array([3.8])

    return {
        "conv1.weight": w1.astype(np.float32),
        "conv1.bias": b1.astype(np.float32),
        "conv2.weight": w2.astype(np.float32),
        "conv2.bias": b2.astype(np.float32),
        "fc.weight": fc.reshape(1, 512).astype(np.float32),
        "fc.bias": fc_bias.astype(np.float32),
    }
