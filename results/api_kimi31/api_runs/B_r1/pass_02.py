# weights_zeroshot.py
import numpy as np
import math


def make_weights():
    """Reversed-sign version of the hand-designed opacity/texture network."""

    conv1_w = np.zeros((16, 1, 5, 5), dtype=np.float64)
    conv1_b = np.zeros(16, dtype=np.float64)
    conv2_w = np.zeros((32, 16, 3, 3), dtype=np.float64)
    conv2_b = np.zeros(32, dtype=np.float64)
    fc_w = np.zeros((1, 512), dtype=np.float64)
    fc_b = np.zeros(1, dtype=np.float64)

    def gaussian5(sigma):
        k = np.zeros((5, 5), dtype=np.float64)
        for r in range(5):
            for c in range(5):
                y = r - 2
                x = c - 2
                k[r, c] = math.exp(-(x * x + y * y) / (2.0 * sigma * sigma))
        return k / np.sum(k)

    def put1(channel, kernel, bias=0.0):
        conv1_w[channel, 0, :, :] = kernel
        conv1_b[channel] = bias

    g1 = gaussian5(1.0)
    put1(0, g1)
    put1(1, -g1, bias=1.0)

    dog_small = 3.0 * (gaussian5(0.65) - gaussian5(1.60))
    dog_large = 3.0 * (gaussian5(0.85) - gaussian5(1.90))
    put1(2, dog_small)
    put1(3, -dog_small)
    put1(12, dog_large)
    put1(13, -dog_large)

    sigma = 1.0
    g = gaussian5(sigma)
    gx = np.zeros((5, 5), dtype=np.float64)
    gy = np.zeros((5, 5), dtype=np.float64)
    for r in range(5):
        for c in range(5):
            x = c - 2
            y = r - 2
            gx[r, c] = -2.0 * (x / (sigma * sigma)) * g[r, c]
            gy[r, c] = -2.0 * (y / (sigma * sigma)) * g[r, c]

    put1(4, gx)
    put1(5, -gx)
    put1(6, gy)
    put1(7, -gy)
    put1(8, math.sqrt(2.0) * (gx + gy))
    put1(9, -math.sqrt(2.0) * (gx + gy))
    put1(10, math.sqrt(2.0) * (gx - gy))
    put1(11, -math.sqrt(2.0) * (gx - gy))

    smooth = np.zeros((3, 3), dtype=np.float64)
    for r in range(3):
        for c in range(3):
            y = r - 1
            x = c - 1
            smooth[r, c] = math.exp(-(x * x + y * y) / (2.0 * 0.8 * 0.8))
    smooth /= np.sum(smooth)

    def add_smoothed(out_channel, in_channel, scale=1.0):
        conv2_w[out_channel, in_channel, :, :] += scale * smooth

    add_smoothed(0, 0)
    add_smoothed(1, 1)
    for inch in (2, 12):
        add_smoothed(2, inch, 0.5)
    for inch in (3, 13):
        add_smoothed(3, inch, 0.5)
    for inch in range(4, 12):
        add_smoothed(4, inch, 0.125)
    for inch in (2, 3, 12, 13):
        add_smoothed(5, inch, 0.25)
    for inch in (4, 5):
        add_smoothed(6, inch, 0.5)
    for inch in (6, 7):
        add_smoothed(7, inch, 0.5)
    for inch in (8, 9, 10, 11):
        add_smoothed(8, inch, 0.25)

    highpass = -np.ones((3, 3), dtype=np.float64) / 8.0
    highpass[1, 1] = 1.0
    conv2_w[9, 0, :, :] = highpass
    conv2_w[10, 0, :, :] = -highpass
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

    # Signs are reversed from pass 1. The overall scale and spatial map
    # are unchanged, so this isolates the direction-of-evidence correction.
    channel_gains = {
        0: -4.0,
        1: 1.5,
        2: -8.0,
        5: -3.0,
        9: -6.0,
        11: 1.0,
    }

    for channel, gain in channel_gains.items():
        for row in range(4):
            for col in range(4):
                flat_index = channel * 16 + row * 4 + col
                fc_w[0, flat_index] = gain * lung_map[row, col]

    fc_b[0] = 1.0

    return {
        "conv1.weight": conv1_w,
        "conv1.bias": conv1_b,
        "conv2.weight": conv2_w,
        "conv2.bias": conv2_b,
        "fc.weight": fc_w,
        "fc.bias": fc_b,
    }
