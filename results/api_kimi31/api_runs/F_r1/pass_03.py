# weights_diag_v3.py
import numpy as np
import math

def make_weights():
    """Darkness plus a hand-designed low-fine-texture detector."""
    conv1_w = np.zeros((16, 1, 5, 5), dtype=np.float64)
    conv1_b = np.zeros(16, dtype=np.float64)
    conv2_w = np.zeros((32, 16, 3, 3), dtype=np.float64)
    conv2_b = np.zeros(32, dtype=np.float64)
    fc_w = np.zeros((1, 512), dtype=np.float64)
    fc_b = np.zeros(1, dtype=np.float64)

    b = np.array([1.0, 4.0, 6.0, 4.0, 1.0])
    G = np.outer(b, b) / 256.0

    dx = np.outer(b, np.array([-1.0, -2.0, 0.0, 2.0, 1.0]))
    dx = dx / np.sum(np.abs(dx))
    dy = dx.T

    yy, xx = np.mgrid[0:5, 0:5]
    d1 = G * (xx - yy)
    d1 = d1 / np.sum(np.abs(d1))
    d2 = G * (xx + yy - 4.0)
    d2 = d2 / np.sum(np.abs(d2))

    delta = np.zeros((5, 5), dtype=np.float64)
    delta[2, 2] = 1.0
    lap = 0.5 * (delta - G)

    conv1_w[0, 0] = G
    conv1_w[1, 0] = -G
    conv1_b[1] = 0.45
    conv1_w[2, 0] = G
    conv1_b[2] = -0.35
    conv1_w[3, 0] = G
    conv1_b[3] = -0.60

    conv1_w[4, 0] = dx
    conv1_w[5, 0] = -dx
    conv1_w[6, 0] = dy
    conv1_w[7, 0] = -dy
    conv1_w[8, 0] = d1
    conv1_w[9, 0] = -d1
    conv1_w[10, 0] = d2
    conv1_w[11, 0] = -d2
    conv1_w[12, 0] = lap
    conv1_w[13, 0] = -lap
    conv1_w[14, 0] = delta
    conv1_w[15, 0] = -G
    conv1_b[15] = 0.30

    avg = np.ones((3, 3), dtype=np.float64) / 9.0
    smooth = np.outer(np.array([1.0, 2.0, 1.0]),
                      np.array([1.0, 2.0, 1.0])) / 16.0

    def add(c, i, kernel, scale=1.0):
        conv2_w[c, i] += scale * kernel

    add(0, 0, avg)
    add(1, 0, smooth)
    add(2, 1, avg)
    add(3, 15, avg)
    add(4, 2, avg)
    add(5, 3, avg)

    for i in (4, 5):
        add(6, i, avg)
    for i in (6, 7):
        add(7, i, avg)
    for i in (8, 9, 10, 11):
        add(8, i, avg, 0.5)
    for i in (12, 13):
        add(9, i, avg)

    for i in (4, 5):
        add(10, i, avg)
    conv2_b[10] = -0.025
    for i in (6, 7):
        add(11, i, avg)
    conv2_b[11] = -0.025

    for i in (4, 5, 6, 7, 12, 13):
        add(12, i, avg, 0.5)

    for i in (4, 5, 6, 7):
        add(13, i, avg, -1.0)
    conv2_b[13] = 0.035

    kx = np.outer(np.array([0.25, 0.5, 0.25]),
                  np.array([-0.5, 0.0, 0.5]))
    ky = kx.T
    add(14, 0, kx)
    add(15, 0, -kx)
    add(16, 0, ky)
    add(17, 0, -ky)

    add(18, 14, avg)
    add(19, 14, avg)
    conv2_b[19] = -0.55
    add(20, 0, avg)
    conv2_b[20] = -0.25
    add(21, 0, avg, -1.0)
    conv2_b[21] = 0.55
    add(22, 0, avg, -1.0)
    conv2_b[22] = 0.25
    add(23, 0, avg)
    conv2_b[23] = -0.55

    for i in (12, 13):
        add(24, i, avg)
    conv2_b[24] = -0.040
    for i in (12, 13):
        add(25, i, avg, -1.0)
    conv2_b[25] = 0.025

    add(26, 0, avg, 0.8)
    for i in (4, 5, 6, 7):
        add(26, i, avg, -1.5)
    conv2_b[26] = -0.12

    add(27, 0, avg, -0.8)
    for i in (4, 5, 6, 7):
        add(27, i, avg, 0.75)
    conv2_b[27] = 0.40

    focal = -np.ones((3, 3), dtype=np.float64) / 8.0
    focal[1, 1] = 1.0
    add(28, 0, focal)
    add(29, 0, -focal)

    horizontal_band = np.zeros((3, 3), dtype=np.float64)
    horizontal_band[0, :] = -0.5
    horizontal_band[1, :] = 1.0
    horizontal_band[2, :] = -0.5
    vertical_band = horizontal_band.T
    add(30, 0, horizontal_band)
    add(31, 0, vertical_band)

    # Logit = 8*(0.45-I) + 300*(S-0.015), where I is channel 0
    # and S is channel 25, the low-fine-texture response.
    for cell in range(16):
        fc_w[0, cell] = -8.0 / 16.0
        fc_w[0, 25 * 16 + cell] = 300.0 / 16.0
    fc_b[0] = 8.0 * 0.45 - 300.0 * 0.015

    return {
        "conv1.weight": conv1_w,
        "conv1.bias": conv1_b,
        "conv2.weight": conv2_w,
        "conv2.bias": conv2_b,
        "fc.weight": fc_w,
        "fc.bias": fc_b,
    }
