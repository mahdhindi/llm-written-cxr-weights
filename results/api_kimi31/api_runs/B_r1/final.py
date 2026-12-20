# weights_zeroshot.py
import numpy as np
import math


def make_weights():
    """Hand-designed anatomically pooled local air-tissue contrast detector."""

    conv1_w = np.zeros((16, 1, 5, 5), dtype=np.float64)
    conv1_b = np.zeros(16, dtype=np.float64)
    conv2_w = np.zeros((32, 16, 3, 3), dtype=np.float64)
    conv2_b = np.zeros(32, dtype=np.float64)
    fc_w = np.zeros((1, 512), dtype=np.float64)
    fc_b = np.zeros(1, dtype=np.float64)

    # Local brightness and its complement, local darkness.
    gaussian = np.zeros((5, 5), dtype=np.float64)
    for row in range(5):
        for col in range(5):
            y = row - 2
            x = col - 2
            gaussian[row, col] = math.exp(-(x * x + y * y) / 2.0)
    gaussian /= np.sum(gaussian)

    conv1_w[0, 0, :, :] = gaussian
    conv1_w[1, 0, :, :] = -gaussian
    conv1_b[1] = 1.0

    # Smooth both measurements before estimating their local extrema.
    smooth = np.zeros((3, 3), dtype=np.float64)
    for row in range(3):
        for col in range(3):
            y = row - 1
            x = col - 1
            smooth[row, col] = math.exp(
                -(x * x + y * y) / (2.0 * 0.8 * 0.8)
            )
    smooth /= np.sum(smooth)

    conv2_w[0, 0, :, :] = smooth
    conv2_w[1, 1, :, :] = smooth

    # Approximately max(local brightness) - min(local brightness).
    conv2_w[11, 0, 1, 1] = 1.0
    conv2_w[11, 1, 1, 1] = 1.0
    conv2_b[11] = -1.0

    # Anatomical weighting: upper inner zones, strong middle/lower lung
    # zones, and reduced weight on the cardiac-side lower inner zone.
    lung_map = np.array([
        [0.00, 0.40, 0.40, 0.00],
        [0.80, 1.00, 1.00, 0.80],
        [1.00, 0.60, 0.40, 1.00],
        [0.00, 0.00, 0.00, 0.00],
    ], dtype=np.float64)
    lung_map /= np.sum(lung_map)

    # Add limited lung-base/diaphragm evidence without renormalising or
    # changing the established upper- and middle-lung contributions.
    lung_map[3, 1] += 0.3 / 7.4
    lung_map[3, 2] += 0.3 / 7.4

    # Reduced dynamic range increases the pneumonia logit.
    for row in range(4):
        for col in range(4):
            index = 11 * 16 + row * 4 + col
            fc_w[0, index] = -10.0 * lung_map[row, col]

    fc_b[0] = 1.0

    return {
        "conv1.weight": conv1_w,
        "conv1.bias": conv1_b,
        "conv2.weight": conv2_w,
        "conv2.bias": conv2_b,
        "fc.weight": fc_w,
        "fc.bias": fc_b,
    }
