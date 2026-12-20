# weights_diag_v2.py
import numpy as np
import math


def make_weights():
    """Hand-designed radiograph feature detector, revision 2."""
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float32)
    c1b = np.zeros((16,), dtype=np.float32)
    c2w = np.zeros((32, 16, 3, 3), dtype=np.float32)
    c2b = np.zeros((32,), dtype=np.float32)
    fcw = np.zeros((1, 512), dtype=np.float32)
    fcb = np.zeros((1,), dtype=np.float32)

    box = np.ones((5, 5), dtype=np.float32) / 25.0
    g1 = np.array([1.0, 2.0, 3.0, 2.0, 1.0], dtype=np.float32)
    gauss = np.outer(g1, g1) / 81.0

    # Local mean, bright excess, and dark deficit.
    c1w[0, 0] = box
    c1w[1, 0] = box
    c1b[1] = -0.30
    c1w[2, 0] = -box
    c1b[2] = 0.30

    # Signed horizontal and vertical derivatives.
    gx = np.zeros((5, 5), dtype=np.float32)
    gx[1:4, 1:4] = np.array(
        [[1.0, 0.0, -1.0],
         [2.0, 0.0, -2.0],
         [1.0, 0.0, -1.0]], dtype=np.float32
    ) / 8.0
    gy = gx.T
    c1w[3, 0] = gx
    c1w[4, 0] = -gx
    c1w[5, 0] = gy
    c1w[6, 0] = -gy

    # Signed diagonal derivatives.
    gd = np.zeros((5, 5), dtype=np.float32)
    gd[1:4, 1:4] = np.array(
        [[2.0, 1.0, 0.0],
         [1.0, 0.0, -1.0],
         [0.0, -1.0, -2.0]], dtype=np.float32
    ) / 6.0
    c1w[7, 0] = gd
    c1w[8, 0] = -gd

    # Signed centre-surround responses.
    lap = np.zeros((5, 5), dtype=np.float32)
    lap[1:4, 1:4] = 1.0 / 8.0
    lap[2, 2] = -1.0
    c1w[9, 0] = lap
    c1w[10, 0] = -lap

    # Direct sampled intensity.
    c1w[11, 0, 2, 2] = 1.0

    # Additional brightness and darkness thresholds.
    c1w[12, 0] = box
    c1b[12] = -0.50
    c1w[13, 0] = -box
    c1b[13] = 0.18

    # Signed broad difference-of-Gaussians responses.
    dog = box - gauss
    c1w[14, 0] = dog
    c1w[15, 0] = -dog

    avg3 = np.ones((3, 3), dtype=np.float32) / 9.0

    def direct(out_ch, in_ch, scale=1.0):
        c2w[out_ch, in_ch, 1, 1] = scale

    def smooth(out_ch, in_ch, scale=1.0):
        c2w[out_ch, in_ch, :, :] = scale * avg3

    smooth(0, 0)
    direct(1, 0)
    smooth(2, 1)
    smooth(3, 2)
    smooth(4, 12)
    smooth(5, 13)

    for out_ch, a, b in [(6, 3, 4), (7, 5, 6), (8, 7, 8),
                         (9, 9, 10), (10, 14, 15)]:
        smooth(out_ch, a, 0.5)
        smooth(out_ch, b, 0.5)

    for in_ch in range(3, 11):
        direct(11, in_ch, 0.125)
    for in_ch in list(range(3, 11)) + [14, 15]:
        direct(12, in_ch, 0.1)

    for out_ch, threshold in [(13, -0.20), (14, -0.35)]:
        direct(out_ch, 0, 1.0)
        for in_ch in range(3, 11):
            direct(out_ch, in_ch, -0.125)
        c2b[out_ch] = threshold

    direct(15, 2, 1.0)
    for in_ch in range(3, 11):
        direct(15, in_ch, 0.125)
    c2b[15] = -0.05

    c2w[16, 0, 1, 1] = 1.0
    c2w[17, 0, 1, 1] = -1.0
    for r in range(3):
        for c in range(3):
            if r != 1 or c != 1:
                c2w[16, 0, r, c] = -1.0 / 8.0
                c2w[17, 0, r, c] = 1.0 / 8.0

    direct(18, 0, 1.0)
    c2b[18] = -0.40
    direct(19, 0, -1.0)
    c2b[19] = 0.40
    direct(20, 0, 1.0)
    c2b[20] = -0.55
    direct(21, 0, -1.0)
    c2b[21] = 0.55
    smooth(22, 11)
    direct(23, 11)
    c2b[23] = -0.35

    for in_ch in range(3, 7):
        direct(24, in_ch, 0.25)
    for in_ch in [9, 10, 14, 15]:
        direct(25, in_ch, 0.25)

    for in_ch in [5, 6]:
        direct(26, in_ch, 0.5)
        direct(27, in_ch, -0.5)
    for in_ch in [3, 4]:
        direct(26, in_ch, -0.5)
        direct(27, in_ch, 0.5)

    direct(28, 0, 1.0)
    direct(28, 14, -0.5)
    direct(28, 15, -0.5)
    c2b[28] = -0.25

    direct(29, 0, 1.0)
    for in_ch in range(3, 11):
        direct(29, in_ch, -0.125)
    c2b[29] = -0.30

    direct(30, 0, -1.0)
    for in_ch in range(3, 11):
        direct(30, in_ch, -0.125)
    c2b[30] = 0.30

    direct(31, 1, 1.0)
    direct(31, 2, 1.0)

    # Revision 2: global texture and darkness readout.
    # NORMAL studies have much stronger edge/rib texture; PNEUMONIA studies
    # have a larger dark-deficit response under these fixed thresholds.
    def uniform(channel, coefficient):
        start = channel * 16
        fcw[0, start:start + 16] = coefficient

    uniform(3, 4.0)    # dark deficit: positive evidence for pneumonia
    uniform(7, -2.0)   # horizontal-edge energy
    uniform(8, -2.0)   # diagonal-edge energy
    uniform(11, -4.0)  # aggregate edge energy
    uniform(12, -2.0)  # aggregate edge and centre-surround energy

    fcb[0] = 2.8

    return {
        "conv1.weight": c1w,
        "conv1.bias": c1b,
        "conv2.weight": c2w,
        "conv2.bias": c2b,
        "fc.weight": fcw,
        "fc.bias": fcb,
    }
