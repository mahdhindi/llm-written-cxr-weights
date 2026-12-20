# weights_diag_v2.py
import numpy as np
import math


def make_weights():
    """Hand-designed detector revised toward dark, low-texture lung fields."""
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float64)
    c1b = np.zeros(16, dtype=np.float64)

    # Local mean.
    c1w[0, 0, :, :] = 1.0 / 25.0

    # Signed centre-surround residuals.
    residual = np.full((5, 5), -1.0 / 25.0, dtype=np.float64)
    residual[2, 2] += 1.0
    c1w[1, 0, :, :] = residual
    c1w[2, 0, :, :] = -residual

    # Smoothed horizontal and vertical derivatives.
    smooth = np.array([1.0, 2.0, 4.0, 2.0, 1.0], dtype=np.float64)
    deriv = np.array([-1.0, -2.0, 0.0, 2.0, 1.0], dtype=np.float64)
    dx = np.outer(smooth, deriv) / 32.0
    dy = dx.T
    c1w[3, 0, :, :] = dx
    c1w[4, 0, :, :] = -dx
    c1w[5, 0, :, :] = dy
    c1w[6, 0, :, :] = -dy

    # Signed diagonal derivatives.
    diagonal = np.zeros((5, 5), dtype=np.float64)
    diagonal[0:2, 0:2] = -0.25
    diagonal[3:5, 3:5] = 0.25
    antidiagonal = np.zeros((5, 5), dtype=np.float64)
    antidiagonal[0:2, 3:5] = -0.25
    antidiagonal[3:5, 0:2] = 0.25
    c1w[7, 0, :, :] = diagonal
    c1w[8, 0, :, :] = -diagonal
    c1w[9, 0, :, :] = antidiagonal
    c1w[10, 0, :, :] = -antidiagonal

    # Bright and dark vertical/horizontal line responses.
    vertical_line = np.outer(
        np.ones(5, dtype=np.float64) / 5.0,
        np.array([-0.5, -0.5, 2.0, -0.5, -0.5], dtype=np.float64)
    )
    horizontal_line = vertical_line.T
    c1w[11, 0, :, :] = vertical_line
    c1w[12, 0, :, :] = -vertical_line
    c1w[13, 0, :, :] = horizontal_line
    c1w[14, 0, :, :] = -horizontal_line

    # Gaussian-smoothed intensity.
    gaussian_1d = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float64)
    c1w[15, 0, :, :] = np.outer(gaussian_1d, gaussian_1d) / 256.0

    c2w = np.zeros((32, 16, 3, 3), dtype=np.float64)
    c2b = np.zeros(32, dtype=np.float64)
    avg = np.ones((3, 3), dtype=np.float64) / 9.0

    # Intensity and upper thresholds.
    upper_thresholds = [None, 0.15, 0.25, 0.35, 0.45, 0.55]
    for channel in range(6):
        c2w[channel, 0, :, :] = avg
        if upper_thresholds[channel] is not None:
            c2b[channel] = -upper_thresholds[channel]

    # Lower thresholds: strong activity means a dark local region.
    lower_thresholds = [0.15, 0.25, 0.35, 0.45, 0.55]
    for offset, threshold in enumerate(lower_thresholds):
        channel = 6 + offset
        c2w[channel, 0, :, :] = -avg
        c2b[channel] = threshold

    # Centre-surround residual energy.
    c2w[11, 1, :, :] = avg
    c2w[11, 2, :, :] = avg

    # Gradient and line energies.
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

    # Bright-smooth and dark-smooth region detectors.
    c2w[17, 0, :, :] = avg
    c2w[17, 1, :, :] = -4.0 * avg
    c2w[17, 2, :, :] = -4.0 * avg
    c2b[17] = -0.25
    c2w[18, 0, :, :] = -avg
    c2w[18, 1, :, :] = -4.0 * avg
    c2w[18, 2, :, :] = -4.0 * avg
    c2b[18] = 0.35

    # Signed diagnostic responses.
    signed_sources = [1, 2, 3, 4, 5, 6, 11, 12, 13, 14]
    for offset, source in enumerate(signed_sources):
        c2w[19 + offset, source, :, :] = avg

    # Local intensity relative to immediate surroundings.
    centre_surround = np.full((3, 3), -1.0 / 8.0, dtype=np.float64)
    centre_surround[1, 1] = 1.0
    c2w[29, 0, :, :] = centre_surround
    c2w[30, 0, :, :] = -centre_surround

    # Thresholded gradient energy.
    for source in (3, 4, 5, 6):
        c2w[31, source, :, :] = avg / 2.0
    c2b[31] = -0.02

    # Soft anatomical lung mask.
    lung = np.array([
        [0.10, 0.20, 0.20, 0.10],
        [0.65, 0.45, 0.45, 0.65],
        [0.80, 0.35, 0.30, 0.80],
        [0.25, 0.05, 0.05, 0.25],
    ], dtype=np.float64)
    lung /= lung.sum()

    fcw = np.zeros((1, 512), dtype=np.float64)

    def add_feature(channel, coefficient):
        start = channel * 16
        fcw[0, start:start + 16] = coefficient * lung.reshape(-1)

    # Low intensity is positive pneumonia evidence.
    add_feature(0, -12.0)

    # Complementary dark-region thresholds. The middle thresholds carry
    # most weight because very dark pixels can also be outside the body.
    add_feature(6, 4.8)
    add_feature(7, 7.2)
    add_feature(8, 7.2)
    add_feature(9, 3.6)
    add_feature(10, 1.8)

    # Pneumonia-positive smoothness/low-texture evidence.
    add_feature(11, -7.2)
    add_feature(18, 4.8)

    # Calibration chosen by design, with approximately symmetric operating
    # margins rather than the heavily saturated pass-1 probabilities.
    fcb = np.array([2.1], dtype=np.float64)

    return {
        "conv1.weight": c1w,
        "conv1.bias": c1b,
        "conv2.weight": c2w,
        "conv2.bias": c2b,
        "fc.weight": fcw,
        "fc.bias": fcb,
    }
