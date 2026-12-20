# weights_zeroshot.py
import numpy as np
import math


def make_weights():
    """Pass 17: test weak outer basal evidence in the range-only network."""

    conv1_w = np.zeros((16, 1, 5, 5), dtype=np.float64)
    conv1_b = np.zeros(16, dtype=np.float64)
    conv2_w = np.zeros((32, 16, 3, 3), dtype=np.float64)
    conv2_b = np.zeros(32, dtype=np.float64)
    fc_w = np.zeros((1, 512), dtype=np.float64)
    fc_b = np.zeros(1, dtype=np.float64)

    g = np.zeros((5, 5), dtype=np.float64)
    for r in range(5):
        for c in range(5):
            y, x = r - 2, c - 2
            g[r, c] = math.exp(-(x * x + y * y) / 2.0)
    g /= np.sum(g)
    conv1_w[0, 0, :, :] = g
    conv1_w[1, 0, :, :] = -g
    conv1_b[1] = 1.0

    smooth = np.zeros((3, 3), dtype=np.float64)
    for r in range(3):
        for c in range(3):
            y, x = r - 1, c - 1
            smooth[r, c] = math.exp(-(x * x + y * y) / (2.0 * 0.8 * 0.8))
    smooth /= np.sum(smooth)
    conv2_w[0, 0, :, :] = smooth
    conv2_w[1, 1, :, :] = smooth
    conv2_w[11, 0, 1, 1] = 1.0
    conv2_w[11, 1, 1, 1] = 1.0
    conv2_b[11] = -1.0

    lung_map = np.array([
        [0.00, 0.40, 0.40, 0.00],
        [0.80, 1.00, 1.00, 0.80],
        [1.00, 0.60, 0.40, 1.00],
        [0.00, 0.00, 0.00, 0.00],
    ], dtype=np.float64)
    lung_map /= np.sum(lung_map)

    # Keep the successful inner basal contribution.
    lung_map[3, 1] += 0.3 / 7.4
    lung_map[3, 2] += 0.3 / 7.4
    # Add only weak evidence from the outer bases.
    lung_map[3, 0] += 0.15 / 7.4
    lung_map[3, 3] += 0.15 / 7.4

    for row in range(4):
        for col in range(4):
            fc_w[0, 11 * 16 + row * 4 + col] = -10.0 * lung_map[row, col]

    fc_b[0] = 1.12

    return {
        "conv1.weight": conv1_w,
        "conv1.bias": conv1_b,
        "conv2.weight": conv2_w,
        "conv2.bias": conv2_b,
        "fc.weight": fc_w,
        "fc.bias": fc_b,
    }
