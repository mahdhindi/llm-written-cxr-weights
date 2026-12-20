# weights_diag_v5.py
import numpy as np
import math


def make_weights():
    """Texture-led detector with raw and thresholded structural energy."""
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float64)
    c1b = np.zeros(16, dtype=np.float64)

    # 0: local mean intensity.
    c1w[0, 0, :, :] = 1.0 / 25.0

    # 1-2: signed centre-surround residuals.
    residual = np.full((5, 5), -1.0 / 25.0)
    residual[2, 2] += 1.0
    c1w[1, 0, :, :] = residual
    c1w[2, 0, :, :] = -residual

    # 3-6: signed smoothed horizontal and vertical derivatives.
    smooth = np.array([1.0, 2.0, 4.0, 2.0, 1.0])
    deriv = np.array([-1.0, -2.0, 0.0, 2.0, 1.0])
    dx = np.outer(smooth, deriv) / 32.0
    dy = dx.T
    c1w[3, 0, :, :] = dx
    c1w[4, 0, :, :] = -dx
    c1w[5, 0, :, :] = dy
    c1w[6, 0, :, :] = -dy

    # 7-10: signed diagonal derivatives.
    diagonal = np.zeros((5, 5))
    diagonal[0:2, 0:2] = -0.25
    diagonal[3:5, 3:5] = 0.25
    antidiagonal = np.zeros((5, 5))
    antidiagonal[0:2, 3:5] = -0.25
    antidiagonal[3:5, 0:2] = 0.25
    c1w[7, 0, :, :] = diagonal
    c1w[8, 0, :, :] = -diagonal
    c1w[9, 0, :, :] = antidiagonal
    c1w[10, 0, :, :] = -antidiagonal

    # 11-14: bright/dark vertical and horizontal line responses.
    vertical_line = np.outer(
        np.ones(5) / 5.0,
        np.array([-0.5, -0.5, 2.0, -0.5, -0.5])
    )
    horizontal_line = vertical_line.T
    c1w[11, 0, :, :] = vertical_line
    c1w[12, 0, :, :] = -vertical_line
    c1w[13, 0, :, :] = horizontal_line
    c1w[14, 0, :, :] = -horizontal_line

    # 15: Gaussian-smoothed intensity.
    g = np.array([1.0, 4.0, 6.0, 4.0, 1.0])
    c1w[15, 0, :, :] = np.outer(g, g) / 256.0

    c2w = np.zeros((32, 16, 3, 3), dtype=np.float64)
    c2b = np.zeros(32, dtype=np.float64)
    avg = np.ones((3, 3)) / 9.0

    # 0-5: mean intensity and upper intensity thresholds.
    upper = [None, 0.15, 0.25, 0.35, 0.45, 0.55]
    for channel in range(6):
        c2w[channel, 0, :, :] = avg
        if upper[channel] is not None:
            c2b[channel] = -upper[channel]

    # 6-10: lower intensity thresholds.
    lower = [0.15, 0.25, 0.35, 0.45, 0.55]
    for offset, threshold in enumerate(lower):
        c2w[6 + offset, 0, :, :] = -avg
        c2b[6 + offset] = threshold

    # 11: unsigned centre-surround residual energy.
    c2w[11, 1, :, :] = avg
    c2w[11, 2, :, :] = avg

    # 12-16: raw gradient and line energies.
    c2w[12, 3, :, :] = avg
    c2w[12, 4, :, :] = avg
    c2w[13, 5, :, :] = avg
    c2w[13, 6, :, :] = avg
    for source in (7, 8, 9, 10):
        c2w[14, source, :, :] = avg / 2.0
    for source in (11, 13):
        c2w[15, source, :, :] = avg
    for source in (12, 14):
        c2w[16, source, :, :] = avg

    # 17-18: bright-smooth and dark-smooth regions.
    c2w[17, 0, :, :] = avg
    c2w[17, 1, :, :] = -4.0 * avg
    c2w[17, 2, :, :] = -4.0 * avg
    c2b[17] = -0.25
    c2w[18, 0, :, :] = -avg
    c2w[18, 1, :, :] = -4.0 * avg
    c2w[18, 2, :, :] = -4.0 * avg
    c2b[18] = 0.35

    # 19: residual energy above a small structural threshold.
    c2w[19, 1, :, :] = avg
    c2w[19, 2, :, :] = avg
    c2b[19] = -0.015

    # 20: strong horizontal/vertical gradient energy.
    for source in (3, 4, 5, 6):
        c2w[20, source, :, :] = avg / 2.0
    c2b[20] = -0.04

    # 21: strong diagonal gradient energy.
    for source in (7, 8, 9, 10):
        c2w[21, source, :, :] = avg / 2.0
    c2b[21] = -0.03

    # 22: sufficiently strong bright/dark line energy.
    for source in (11, 12, 13, 14):
        c2w[22, source, :, :] = avg / 2.0
    c2b[22] = -0.02

    # 23-28: retain signed responses as unused diagnostics.
    sources = [3, 4, 5, 6, 11, 12]
    for offset, source in enumerate(sources):
        c2w[23 + offset, source, :, :] = avg

    # 29-30: local intensity relative to immediate surroundings.
    centre = np.full((3, 3), -1.0 / 8.0)
    centre[1, 1] = 1.0
    c2w[29, 0, :, :] = centre
    c2w[30, 0, :, :] = -centre

    # 31: lower-threshold horizontal/vertical gradient energy.
    for source in (3, 4, 5, 6):
        c2w[31, source, :, :] = avg / 2.0
    c2b[31] = -0.02

    spatial = np.full((4, 4), 1.0 / 16.0)
    fcw = np.zeros((1, 512))

    def add_feature(channel, coefficient):
        start = channel * 16
        fcw[0, start:start + 16] = coefficient * spatial.reshape(-1)

    # Secondary brightness/darkness evidence.
    add_feature(0, -3.0)
    add_feature(6, 0.75)
    add_feature(7, 1.5)
    add_feature(8, 2.25)
    add_feature(9, 1.5)
    add_feature(10, 0.75)

    # Established raw low-texture evidence.
    add_feature(11, -20.0)
    add_feature(12, -12.0)
    add_feature(13, -8.0)
    add_feature(14, -4.0)
    add_feature(15, -6.0)
    add_feature(16, -6.0)
    add_feature(31, -8.0)

    # Complementary thresholded structural evidence.
    add_feature(19, -8.0)
    add_feature(20, -6.0)
    add_feature(21, -4.0)
    add_feature(22, -4.0)

    add_feature(18, 2.0)

    fcb = np.array([4.3])

    return {
        "conv1.weight": c1w,
        "conv1.bias": c1b,
        "conv2.weight": c2w,
        "conv2.bias": c2b,
        "fc.weight": fcw,
        "fc.bias": fcb,
    }
