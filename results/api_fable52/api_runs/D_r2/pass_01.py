# weights_examples_practice_v1.py
import numpy as np
import math

def make_weights():
    # ---------- conv1 ----------
    b = np.array([1.0, 4.0, 6.0, 4.0, 1.0])
    G = np.outer(b, b) / 256.0                      # 5x5 binomial blur, sum 1
    d = np.array([-1.0, -2.0, 0.0, 2.0, 1.0])
    Dy = np.outer(d, b) / 48.0                      # vertical derivative (unit step -> ~1), smoothed along columns
    Dx = Dy.T.copy()                                # horizontal derivative

    w1 = np.zeros((16, 1, 5, 5)); b1 = np.zeros(16)
    M, INV, BLK, YP, YN, XP, XN = 0, 1, 2, 3, 4, 5, 6
    w1[M, 0] = G                                    # m          -> pooled: local max of m
    w1[INV, 0] = -G; b1[INV] = 1.0                  # 1 - m      -> pooled: 1 - local min of m
    w1[BLK, 0] = -G; b1[BLK] = 0.06                 # relu(0.06 - m): true black (padding / air)
    w1[YP, 0] = Dy;  w1[YN, 0] = -Dy                # rib edges, both polarities
    w1[XP, 0] = Dx;  w1[XN, 0] = -Dx                # vertical edges, both polarities
    # filters 7..15 unused (zero)

    # ---------- conv2 ----------
    w2 = np.zeros((32, 16, 3, 3)); b2 = np.zeros(32)

    # 0: BLACK indicator (local max of m below 0.06)
    w2[0, M, 1, 1] = -1.0 / 0.06; b2[0] = 1.0

    # 1,2,3: D_t = relu(t - min m), zeroed next to true black
    for ch, t in ((1, 0.25), (2, 0.45), (3, 0.65)):
        w2[ch, INV, 1, 1] = 1.0
        b2[ch] = -(1.0 - t)
        w2[ch, BLK, :, :] = -15.0

    # 4,5: local contrast (max m - min m), low / high threshold, interior only
    for ch, thr in ((4, 0.2), (5, 1.2)):
        w2[ch, M, 1, 1] = 4.0
        w2[ch, INV, 1, 1] = 4.0
        b2[ch] = -4.0 - thr
        w2[ch, BLK, :, :] = -60.0

    # 6,7: rib (horizontal-edge) energy, low / high threshold, interior only
    for ch, thr in ((6, 0.3), (7, 1.3)):
        w2[ch, YP, 1, 1] = 4.0
        w2[ch, YN, 1, 1] = 4.0
        b2[ch] = -thr
        w2[ch, BLK, :, :] = -60.0

    # 8,9: vertical-edge energy (heart border / chest wall), low / high threshold, interior only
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
    side = np.zeros((4, 4))
    side[1:3, 0] = 1.0
    side[1:3, 3] = 1.0

    fc = np.zeros((32, 4, 4))
    a = 1.0
    # f(P) = 5*D65 - 15*D45 + 10*D25 : -1 for aerated lung, +1 for hazy lung, 0 for bright tissue
    fc[3] = a * 5.0 * Lw
    fc[2] = -a * 15.0 * Lw
    fc[1] = a * 10.0 * Lw
    # saturated contrast / edge terms (low minus high threshold), crisp = normal
    fc[4] = -1.0 * Lw; fc[5] = 1.0 * Lw
    fc[6] = -0.5 * Lw; fc[7] = 0.5 * Lw
    fc[8] = -0.5 * Lw; fc[9] = 0.5 * Lw
    # black background beside the chest = normal positioning
    fc[0] = -1.5 * side

    fc_bias = np.array([3.0])

    return {
        "conv1.weight": w1.astype(np.float32),
        "conv1.bias": b1.astype(np.float32),
        "conv2.weight": w2.astype(np.float32),
        "conv2.bias": b2.astype(np.float32),
        "fc.weight": fc.reshape(1, 512).astype(np.float32),
        "fc.bias": fc_bias.astype(np.float32),
    }
