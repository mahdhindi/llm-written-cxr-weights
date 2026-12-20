# weights_diag_final.py
import numpy as np
import math


def make_weights():
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float32)
    c1b = np.zeros(16, dtype=np.float32)
    c2w = np.zeros((32, 16, 3, 3), dtype=np.float32)
    c2b = np.zeros(32, dtype=np.float32)
    fcw = np.zeros((1, 512), dtype=np.float32)
    fcb = np.zeros(1, dtype=np.float32)

    box = np.ones((5, 5), dtype=np.float32) / 25.0
    gauss = np.outer(
        np.array([1, 2, 3, 2, 1], dtype=np.float32),
        np.array([1, 2, 3, 2, 1], dtype=np.float32)
    ) / 81.0
    avg3 = np.ones((3, 3), dtype=np.float32) / 9.0

    # conv1: local mean, thresholded intensity, and darkness.
    c1w[0, 0] = box
    c1w[1, 0] = box
    c1b[1] = -0.30
    c1w[2, 0] = -box
    c1b[2] = 0.30

    # Opposite-signed horizontal derivatives.
    gx = np.zeros((5, 5), dtype=np.float32)
    gx[1:4, 1:4] = np.array(
        [[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=np.float32
    ) / 8.0
    c1w[3, 0], c1w[4, 0] = gx, -gx

    # Opposite-signed vertical derivatives.
    c1w[5, 0], c1w[6, 0] = gx.T, -gx.T

    # Opposite-signed diagonal derivatives.
    gd = np.zeros((5, 5), dtype=np.float32)
    gd[1:4, 1:4] = np.array(
        [[2, 1, 0], [1, 0, -1], [0, -1, -2]], dtype=np.float32
    ) / 6.0
    c1w[7, 0], c1w[8, 0] = gd, -gd

    # Opposite-signed centre-surround responses.
    lap = np.zeros((5, 5), dtype=np.float32)
    lap[1:4, 1:4] = 1.0 / 8.0
    lap[2, 2] = -1.0
    c1w[9, 0], c1w[10, 0] = lap, -lap

    # Sampled intensity and additional fixed intensity thresholds.
    c1w[11, 0, 2, 2] = 1.0
    c1w[12, 0] = box
    c1b[12] = -0.50
    c1w[13, 0] = -box
    c1b[13] = 0.18

    # Opposite-signed difference-of-Gaussians responses.
    dog = box - gauss
    c1w[14, 0], c1w[15, 0] = dog, -dog

    def direct(out_ch, in_ch, scale=1.0):
        c2w[out_ch, in_ch, 1, 1] = scale

    def smooth(out_ch, in_ch, scale=1.0):
        c2w[out_ch, in_ch] = scale * avg3

    # Intensity and thresholded-intensity channels.
    smooth(0, 0)
    direct(1, 0)
    smooth(2, 1)
    smooth(3, 2)
    smooth(4, 12)
    smooth(5, 13)

    # Orientation-specific and centre-surround texture channels.
    for out_ch, a, b in [(6, 3, 4), (7, 5, 6), (8, 7, 8),
                         (9, 9, 10), (10, 14, 15)]:
        smooth(out_ch, a, 0.5)
        smooth(out_ch, b, 0.5)

    # Channel 11: aggregate unsigned edge/texture response.
    for k in range(3, 11):
        direct(11, k, 0.125)

    # Channel 12: broader aggregate including difference-of-Gaussians.
    for k in list(range(3, 11)) + [14, 15]:
        direct(12, k, 0.1)

    # Bright responses with texture penalties.
    for out_ch, threshold in [(13, -0.20), (14, -0.35)]:
        direct(out_ch, 0)
        for k in range(3, 11):
            direct(out_ch, k, -0.125)
        c2b[out_ch] = threshold

    # Darkness combined with texture.
    direct(15, 2)
    for k in range(3, 11):
        direct(15, k, 0.125)
    c2b[15] = -0.05

    # Local bright and dark centre-surround blobs.
    c2w[16, 0, 1, 1] = 1.0
    c2w[17, 0, 1, 1] = -1.0
    for r in range(3):
        for c in range(3):
            if (r, c) != (1, 1):
                c2w[16, 0, r, c] = -1.0 / 8.0
                c2w[17, 0, r, c] = 1.0 / 8.0

    # Additional fixed intensity thresholds.
    direct(18, 0)
    c2b[18] = -0.40
    direct(19, 0, -1.0)
    c2b[19] = 0.40
    direct(20, 0)
    c2b[20] = -0.55
    direct(21, 0, -1.0)
    c2b[21] = 0.55

    # Sampled intensity channels.
    smooth(22, 11)
    direct(23, 11)
    c2b[23] = -0.35

    # Alternative texture aggregates.
    for k in range(3, 7):
        direct(24, k, 0.25)
    for k in [9, 10, 14, 15]:
        direct(25, k, 0.25)

    # Opposite-signed orientation contrasts.
    for k in [5, 6]:
        direct(26, k, 0.5)
        direct(27, k, -0.5)
    for k in [3, 4]:
        direct(26, k, -0.5)
        direct(27, k, 0.5)

    # Additional bright-smooth responses.
    direct(28, 0)
    direct(28, 14, -0.5)
    direct(28, 15, -0.5)
    c2b[28] = -0.25

    direct(29, 0)
    for k in range(3, 11):
        direct(29, k, -0.125)
    c2b[29] = -0.30

    # Local darkness channel, retained for diagnostics but unused by fc.
    c2w[30, 0, :, :] = -avg3
    c2b[30] = 0.15

    # Channel 31: positive response where aggregate texture is below 0.015.
    for k in range(3, 11):
        direct(31, k, -0.125)
    c2b[31] = 0.015

    # Lung-centred spatial weighting, normalized to sum to 16.
    spatial = np.array(
        [[0.4, 0.6, 0.6, 0.4],
         [0.8, 1.4, 1.4, 0.8],
         [0.8, 1.4, 1.4, 0.8],
         [0.4, 0.6, 0.6, 0.4]], dtype=np.float32
    )
    spatial *= 16.0 / spatial.sum()

    for r in range(4):
        for c in range(4):
            fcw[0, 11 * 16 + r * 4 + c] = -40.0 * spatial[r, c]
            fcw[0, 31 * 16 + r * 4 + c] = 40.0 * spatial[r, c]

    fcb[0] = 11.0

    return {
        "conv1.weight": c1w,
        "conv1.bias": c1b,
        "conv2.weight": c2w,
        "conv2.bias": c2b,
        "fc.weight": fcw,
        "fc.bias": fcb,
    }
