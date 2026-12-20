# weights_zeroshot.py
import numpy as np
import math

def make_weights():
    """Return hand-designed weights for the specified WrittenCNN."""

    # ------------------------------------------------------------------
    # conv1: local brightness, signed edges, and local contrast detectors
    # ------------------------------------------------------------------
    w1 = np.zeros((16, 5, 5), dtype=np.float32)
    b1 = np.zeros(16, dtype=np.float32)

    yy, xx = np.mgrid[0:5, 0:5]
    rr2 = (yy - 2.0) ** 2 + (xx - 2.0) ** 2

    def gaussian(sigma):
        k = np.exp(-rr2 / (2.0 * sigma * sigma))
        return k / np.sum(k)

    # 0: isotropic local mean.
    w1[0] = gaussian(1.15)

    # 1: broader box mean.
    w1[1] = np.ones((5, 5), dtype=np.float32) / 25.0

    # 2 and 3: directionally elongated local means.
    vertical_profile = np.array([0.0, 1.0, 2.0, 1.0, 0.0])
    horizontal_profile = np.array([1.0, 4.0, 6.0, 4.0, 1.0])
    horizontal_mean = np.outer(vertical_profile, horizontal_profile)
    horizontal_mean /= np.sum(horizontal_mean)
    w1[2] = horizontal_mean
    w1[3] = horizontal_mean.T

    # 4-7: positive and negative smoothed first derivatives.
    dv = np.zeros((5, 5), dtype=np.float32)
    dv[1:4, 1:4] = np.array(
        [[-1.0, -2.0, -1.0],
         [ 0.0,  0.0,  0.0],
         [ 1.0,  2.0,  1.0]], dtype=np.float32
    ) / 8.0
    dh = dv.T
    w1[4], w1[5] = dv, -dv
    w1[6], w1[7] = dh, -dh

    # 8-9: signed isotropic Laplacian.
    lap = np.zeros((5, 5), dtype=np.float32)
    lap[1:4, 1:4] = np.array(
        [[0.0,  1.0, 0.0],
         [1.0, -4.0, 1.0],
         [0.0,  1.0, 0.0]], dtype=np.float32
    ) / 4.0
    w1[8], w1[9] = lap, -lap

    # 10-13: signed horizontal and vertical second derivatives.
    second_h = np.zeros((5, 5), dtype=np.float32)
    second_h[1:4, 1:4] = np.array(
        [[1.0, -2.0, 1.0],
         [2.0, -4.0, 2.0],
         [1.0, -2.0, 1.0]], dtype=np.float32
    ) / 8.0
    second_v = second_h.T
    w1[10], w1[11] = second_h, -second_h
    w1[12], w1[13] = second_v, -second_v

    # 14-15: signed band-pass responses for larger cloudy structures.
    dog = 2.0 * (gaussian(0.75) - gaussian(1.80))
    dog -= np.mean(dog)
    w1[14], w1[15] = dog, -dog

    # ------------------------------------------------------------------
    # conv2: spatially sustained opacity, aeration, and texture features
    # ------------------------------------------------------------------
    w2 = np.zeros((32, 16, 3, 3), dtype=np.float32)
    b2 = np.zeros(32, dtype=np.float32)
    avg3 = np.ones((3, 3), dtype=np.float32) / 9.0

    def set_average(channel, source_coefficients, bias):
        """Average selected conv1 maps over 3x3, then apply a bias."""
        b2[channel] = bias
        for source, coefficient in source_coefficients:
            w2[channel, source] = coefficient * avg3

    # Sustained brightness above six thresholds.
    opacity_thresholds = [0.18, 0.26, 0.34, 0.42, 0.50, 0.60]
    for channel, threshold in enumerate(opacity_thresholds):
        set_average(channel, [(0, 1.0)], -threshold)

    # Darkness below four thresholds: a complementary aeration measurement.
    darkness_thresholds = [0.16, 0.24, 0.32, 0.40]
    for offset, threshold in enumerate(darkness_thresholds):
        set_average(6 + offset, [(0, -1.0)], threshold)

    # More broadly smoothed opacity, intended to favour cloud-like disease.
    broad_thresholds = [0.25, 0.35, 0.45, 0.55]
    for offset, threshold in enumerate(broad_thresholds):
        set_average(10 + offset, [(1, 1.0)], -threshold)

    # Unthresholded local brightness and extreme darkness.
    set_average(14, [(0, 1.0)], 0.0)
    set_average(15, [(0, -1.0)], 0.12)

    gradient_sources = [(4, 1.0), (5, 1.0), (6, 1.0), (7, 1.0)]

    # Fine and strong edge energy.
    set_average(16, gradient_sources, -0.005)
    set_average(17, gradient_sources, -0.030)

    # Fine and strong isotropic high-frequency energy.
    set_average(18, [(8, 1.0), (9, 1.0)], -0.005)
    set_average(19, [(8, 1.0), (9, 1.0)], -0.030)

    # Directional second-derivative texture.
    set_average(20, [(10, 1.0), (11, 1.0)], -0.005)
    set_average(21, [(12, 1.0), (13, 1.0)], -0.005)

    # Larger-scale contrast and cloud boundaries.
    set_average(22, [(14, 1.0), (15, 1.0)], -0.005)
    set_average(23, [(14, 1.0), (15, 1.0)], -0.030)

    # Directionally smoothed opacity.
    set_average(24, [(2, 1.0)], -0.32)
    set_average(25, [(3, 1.0)], -0.32)

    # Directional anisotropy; retained as features but not used initially.
    set_average(26, [(2, 1.0), (3, -1.0)], 0.0)
    set_average(27, [(2, -1.0), (3, 1.0)], 0.0)

    # Clear lung: dark and smooth. Haze/consolidation: bright and smooth.
    clear_sources = [(0, -1.0)] + [(s, -2.0) for s in [4, 5, 6, 7]]
    hazy_sources = [(0, 1.0)] + [(s, -2.0) for s in [4, 5, 6, 7]]
    set_average(28, clear_sources, 0.30)
    set_average(29, hazy_sources, -0.24)
    set_average(30, hazy_sources, -0.45)

    # Exceptionally bright regions, usually bone or other dense tissue.
    set_average(31, [(0, 1.0)], -0.70)

    # ------------------------------------------------------------------
    # fc: anatomically weighted lung score
    # ------------------------------------------------------------------
    fc = np.zeros((1, 512), dtype=np.float32)

    # Rows run from apices to upper abdomen. Columns run from the
    # patient's right lateral side to the patient's left lateral side.
    anatomy = np.array(
        [[0.00, 0.04, 0.04, 0.00],
         [0.02, 0.16, 0.16, 0.02],
         [0.03, 0.20, 0.20, 0.03],
         [0.00, 0.05, 0.05, 0.00]],
        dtype=np.float32
    )
    anatomy /= np.sum(anatomy)

    scale = 5.0
    coefficients = np.zeros(32, dtype=np.float32)

    # Piecewise-monotonic opacity score.
    coefficients[0:6] = [1.0, 1.0, 1.0, 1.0, 0.8, 0.6]

    # Aerated dark lung argues against pneumonia.
    coefficients[6:10] = [-0.5, -0.7, -0.8, -0.6]

    # A smaller contribution from broadly smoothed cloudy opacity.
    coefficients[10:14] = 0.25 * np.array(
        [0.5, 0.7, 0.8, 0.6], dtype=np.float32
    )

    coefficients[14] = 0.20    # mean brightness
    coefficients[15] = -0.30   # exceptionally dark aerated lung

    # Conservative texture weights: strong bone edges receive no bonus.
    coefficients[16] = 1.50
    coefficients[17] = 0.00
    coefficients[18] = 0.50
    coefficients[19] = 0.00
    coefficients[20] = 0.25
    coefficients[21] = 0.25
    coefficients[22] = 1.00
    coefficients[23] = 0.00

    coefficients[24] = 0.15
    coefficients[25] = 0.15
    coefficients[26] = 0.00
    coefficients[27] = 0.00

    coefficients[28] = -0.50   # dark, smooth, clear lung
    coefficients[29] = 0.50    # smooth hazy opacity
    coefficients[30] = 0.40    # dense smooth opacity
    coefficients[31] = 0.00

    for channel in range(32):
        for row in range(4):
            for col in range(4):
                index = channel * 16 + row * 4 + col
                fc[0, index] = (
                    scale * coefficients[channel] * anatomy[row, col]
                )

    fc_bias = np.array([-3.0], dtype=np.float32)

    return {
        "conv1.weight": w1.reshape(16, 1, 5, 5),
        "conv1.bias": b1,
        "conv2.weight": w2,
        "conv2.bias": b2,
        "fc.weight": fc,
        "fc.bias": fc_bias,
    }
