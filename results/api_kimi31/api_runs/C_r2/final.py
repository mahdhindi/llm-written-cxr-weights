# weights_examples.py
import numpy as np
import math


def make_weights():
    """Return deterministic, hand-designed weights for WrittenCNN."""
    w1 = np.zeros((16, 1, 5, 5), dtype=np.float32)
    b1 = np.zeros(16, dtype=np.float32)

    # Two stable local brightness estimates.
    w1[0, 0] = np.ones((5, 5), dtype=np.float32) / 25.0

    yy, xx = np.mgrid[-2:3, -2:3]
    gauss = np.exp(-(xx * xx + yy * yy) / (2.0 * 1.15 * 1.15))
    gauss = gauss / gauss.sum()
    w1[15, 0] = gauss

    # Smoothed first derivatives, normalized by absolute weight sum.
    smooth = np.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 9.0
    deriv = np.array([-1.0, -1.0, 0.0, 1.0, 1.0]) / 4.0
    dx = np.outer(smooth, deriv)
    dx = dx / np.abs(dx).sum()
    dy = dx.T

    w1[1, 0], w1[2, 0] = dx, -dx
    w1[3, 0], w1[4, 0] = dy, -dy

    diag_a = dx + dy
    diag_a = diag_a / np.abs(diag_a).sum()
    diag_b = dx - dy
    diag_b = diag_b / np.abs(diag_b).sum()
    w1[5, 0], w1[6, 0] = diag_a, -diag_a
    w1[7, 0], w1[8, 0] = diag_b, -diag_b

    # Fine isotropic residual and its opposite sign.
    g_fine = np.exp(-(xx * xx + yy * yy) / (2.0 * 0.9 * 0.9))
    g_fine = g_fine / g_fine.sum()
    delta = np.zeros((5, 5), dtype=np.float64)
    delta[2, 2] = 1.0
    residual = delta - g_fine
    residual = residual / np.abs(residual).sum()
    w1[9, 0], w1[10, 0] = residual, -residual

    # Directional second derivatives.
    second = np.array([0.0, 1.0, -2.0, 1.0, 0.0])
    d2x = np.outer(smooth, second)
    d2x = d2x / np.abs(d2x).sum()
    d2y = d2x.T
    w1[11, 0], w1[12, 0] = d2x, -d2x
    w1[13, 0], w1[14, 0] = d2y, -d2y

    w2 = np.zeros((32, 16, 3, 3), dtype=np.float32)
    b2 = np.zeros(32, dtype=np.float32)

    # J: equally blended box/Gaussian brightness, smoothed over 3x3.
    jmix = np.zeros((16, 3, 3), dtype=np.float32)
    jmix[0] = 0.5 / 9.0
    jmix[15] = 0.5 / 9.0
    w2[0] = jmix

    # Soft upper brightness thresholds.
    upper_thresholds = [0.18, 0.26, 0.34, 0.42, 0.52]
    for channel, threshold in enumerate(upper_thresholds, start=1):
        w2[channel] = 4.0 * jmix
        b2[channel] = -4.0 * threshold

    # Soft lower darkness thresholds.
    for channel, threshold in [(6, 0.20), (7, 0.30)]:
        w2[channel] = -4.0 * jmix
        b2[channel] = 4.0 * threshold

    def energy(channel, sources, gain, bias=0.0):
        for source in sources:
            w2[channel, source] = gain / (len(sources) * 9.0)
        b2[channel] = bias

    # E: average rectified gradient energy over all four orientations.
    all_gradients = list(range(1, 9))
    energy(8, all_gradients, 12.0)
    energy(9, all_gradients, 12.0, -0.25)
    energy(10, all_gradients, 12.0, -0.60)
    energy(11, [1, 2, 3, 4], 12.0)
    energy(12, [5, 6, 7, 8], 12.0)

    # Fine residual energies.
    energy(13, [9, 10], 24.0)
    energy(14, [9, 10], 24.0, -0.20)
    energy(15, [11, 12, 13, 14], 24.0)

    # Coarse signed contrast, using J rather than raw pixels.
    centre_surround = -np.ones((3, 3), dtype=np.float32) / 9.0
    centre_surround[1, 1] = 8.0 / 9.0
    for channel, sign in [(16, 1.0), (17, -1.0)]:
        w2[channel, 0] = sign * 8.0 * 0.5 * centre_surround
        w2[channel, 15] = sign * 8.0 * 0.5 * centre_surround

    kx = np.array(
        [[-1.0, 0.0, 1.0],
         [-2.0, 0.0, 2.0],
         [-1.0, 0.0, 1.0]], dtype=np.float32
    ) / 8.0
    ky = kx.T
    for channel, kernel in [(18, kx), (19, -kx), (20, ky), (21, -ky)]:
        w2[channel, 0] = 8.0 * 0.5 * kernel
        w2[channel, 15] = 8.0 * 0.5 * kernel

    # Bright but relatively smooth opacity: 4*(J-t) - penalty*E.
    for channel, threshold, penalty in [(22, 0.30, 0.35),
                                        (23, 0.42, 0.25)]:
        w2[channel] = 4.0 * jmix
        for source in all_gradients:
            w2[channel, source] -= penalty * 12.0 / (8.0 * 9.0)
        b2[channel] = -4.0 * threshold

    # Mid-grey mottling and texture relative to local brightness.
    w2[24] = 2.0 * jmix
    for source in all_gradients:
        w2[24, source] += 0.5 * 12.0 / (8.0 * 9.0)
    b2[24] = -2.0 * 0.28 - 0.25

    w2[25] = -2.0 * jmix
    for source in all_gradients:
        w2[25, source] += 12.0 / (8.0 * 9.0)

    # Extreme intensity and strong local-activity features.
    w2[26] = 4.0 * jmix
    b2[26] = -4.0 * 0.65
    w2[27] = -4.0 * jmix
    b2[27] = 4.0 * 0.12

    for channel, sign in [(28, 1.0), (29, -1.0)]:
        w2[channel, 0] = sign * 8.0 * 0.5 * centre_surround
        w2[channel, 15] = sign * 8.0 * 0.5 * centre_surround
        b2[channel] = -0.15

    energy(30, all_gradients, 12.0, -0.80)
    energy(31, [9, 10, 11, 12, 13, 14], 24.0, -0.45)

    fc = np.zeros((1, 512), dtype=np.float32)

    # Regional lung map: middle rows dominate; lower central image-right
    # is downweighted because it frequently contains cardiac silhouette.
    lung = np.array(
        [[0.05, 0.10, 0.10, 0.05],
         [0.40, 1.00, 0.45, 0.65],
         [0.60, 0.90, 0.30, 0.70],
         [0.15, 0.25, 0.10, 0.15]], dtype=np.float32
    )
    lung = lung / lung.sum()

    # Slightly more central map for patchiness and coarse texture.
    texture = np.array(
        [[0.00, 0.10, 0.10, 0.00],
         [0.25, 1.00, 0.80, 0.25],
         [0.35, 1.00, 0.65, 0.35],
         [0.00, 0.20, 0.10, 0.00]], dtype=np.float32
    )
    texture = texture / texture.sum()

    def put(channel, scale, spatial_map):
        start = channel * 16
        fc[0, start:start + 16] = (scale * spatial_map).reshape(-1)

    # Lung-to-global brightness contrast; coefficients sum to zero.
    put(0, 1.0, 2.0 * lung - 2.0 / 16.0)

    # Main monotone opacity score.
    put(1, 0.50, lung)
    put(2, 3.00, lung)
    put(3, 3.00, lung)
    put(4, 2.00, lung)
    put(5, 1.00, lung)
    put(6, -0.50, lung)
    put(7, -2.00, lung)

    # Deliberately weaker patchiness/texture evidence.
    put(9, 0.15, texture)
    put(10, 0.25, texture)
    put(13, 0.05, texture)
    put(14, 0.20, texture)
    put(15, 0.05, texture)
    put(16, 0.10, texture)
    put(17, 0.10, texture)
    for channel in [18, 19, 20, 21]:
        put(channel, 0.04, texture)

    put(22, 0.40, lung)
    put(23, 0.60, lung)
    put(24, 0.25, texture)
    put(25, -0.10, texture)
    put(26, 0.05, lung)
    put(27, -0.50, lung)
    put(28, 0.08, texture)
    put(29, 0.08, texture)
    put(30, 0.05, texture)
    put(31, 0.08, texture)

    # Fixed operating point; global logit scaling/offset does not alter AUROC.
    fc_bias = np.array([-1.50], dtype=np.float32)

    return {
        "conv1.weight": w1,
        "conv1.bias": b1,
        "conv2.weight": w2,
        "conv2.bias": b2,
        "fc.weight": fc,
        "fc.bias": fc_bias,
    }
