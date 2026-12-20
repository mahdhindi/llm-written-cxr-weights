# weights_examples_practice_v1.py
import numpy as np
import math


def make_weights():
    """Hand-designed low-pass, darkness, edge, and texture measurements."""
    conv1_w = np.zeros((16, 1, 5, 5), dtype=np.float32)
    conv1_b = np.zeros((16,), dtype=np.float32)
    conv2_w = np.zeros((32, 16, 3, 3), dtype=np.float32)
    conv2_b = np.zeros((32,), dtype=np.float32)
    fc_w = np.zeros((1, 512), dtype=np.float32)
    fc_b = np.zeros((1,), dtype=np.float32)

    # Separable binomial low-pass filter, with unit DC gain.
    g = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32) / 16.0
    lowpass = np.outer(g, g).astype(np.float32)

    # 0: local brightness. 1: complementary local darkness.
    conv1_w[0, 0] = lowpass
    conv1_w[1, 0] = -lowpass
    conv1_b[1] = 1.0

    # Smoothed first derivatives; adjacent channels are sign pairs.
    dx = np.array([0.0, -1.0, 0.0, 1.0, 0.0], dtype=np.float32) / 2.0
    dy = dx.copy()
    kernel_x = np.outer(g, dx)
    kernel_y = np.outer(dy, g)
    conv1_w[2, 0] = kernel_x
    conv1_w[3, 0] = -kernel_x
    conv1_w[4, 0] = kernel_y
    conv1_w[5, 0] = -kernel_y

    # Diagonal finite differences, each with its opposite-sign partner.
    diag1 = np.zeros((5, 5), dtype=np.float32)
    diag2 = np.zeros((5, 5), dtype=np.float32)
    diag1[1, 1] = -0.5
    diag1[3, 3] = 0.5
    diag2[1, 3] = -0.5
    diag2[3, 1] = 0.5
    conv1_w[6, 0] = diag1
    conv1_w[7, 0] = -diag1
    conv1_w[8, 0] = diag2
    conv1_w[9, 0] = -diag2

    # Difference of Gaussians: fine local structure rather than illumination.
    dog = 2.0 * (lowpass - np.full((5, 5), 1.0 / 25.0, dtype=np.float32))
    conv1_w[10, 0] = dog
    conv1_w[11, 0] = -dog

    # Directional second derivatives for line/rib-like structure.
    dxx = np.array([0.0, 1.0, -2.0, 1.0, 0.0], dtype=np.float32)
    second_x = np.outer(g, dxx)
    second_y = np.outer(dxx, g)
    conv1_w[12, 0] = second_x
    conv1_w[13, 0] = -second_x
    conv1_w[14, 0] = second_y
    conv1_w[15, 0] = -second_y

    smooth = np.outer(
        np.array([1.0, 2.0, 1.0], dtype=np.float32),
        np.array([1.0, 2.0, 1.0], dtype=np.float32)
    ) / 16.0
    box = np.full((3, 3), 1.0 / 9.0, dtype=np.float32)

    def smoothed(out_channel, sources):
        """Add smoothed signed input-channel contributions."""
        for in_channel, coefficient in sources:
            conv2_w[out_channel, in_channel] += coefficient * smooth

    # Basic regional intensity and edge measurements.
    smoothed(0, [(0, 1.0)])
    smoothed(1, [(1, 1.0)])
    smoothed(2, [(2, 1.0), (3, 1.0)])
    smoothed(3, [(4, 1.0), (5, 1.0)])
    smoothed(4, [(6, 0.5), (7, 0.5), (8, 0.5), (9, 0.5)])
    smoothed(5, [(2, 0.5), (3, 0.5), (4, 0.5),
                 (5, 0.5), (6, 0.25), (7, 0.25),
                 (8, 0.25), (9, 0.25)])
    smoothed(6, [(10, 1.0)])
    smoothed(7, [(11, 1.0)])
    smoothed(8, [(10, 1.0), (11, 1.0)])
    smoothed(9, [(12, 1.0), (13, 1.0)])
    smoothed(10, [(14, 1.0), (15, 1.0)])

    # Fixed intensity thresholds and local intensity range.
    smoothed(11, [(0, 1.0)])
    conv2_b[11] = -0.45
    smoothed(12, [(0, 1.0)])
    conv2_b[12] = -0.65
    smoothed(13, [(1, 1.0)])
    conv2_b[13] = -0.55
    smoothed(14, [(1, 1.0)])
    conv2_b[14] = -0.75
    smoothed(15, [(0, 1.0), (1, 1.0)])
    conv2_b[15] = -1.0

    # Broader intensity measurements.
    conv2_w[16, 0] = box
    conv2_w[17, 1] = box

    # Positive and negative 3x3 local intensity contrasts.
    peak = -box.copy()
    peak[1, 1] += 1.0
    conv2_w[18, 0] = peak
    conv2_w[19, 0] = -peak

    # Thresholded edge, band-pass, and flatness measurements.
    smoothed(20, [(2, 1.0), (3, 1.0)])
    conv2_b[20] = -0.03
    smoothed(21, [(4, 1.0), (5, 1.0)])
    conv2_b[21] = -0.03
    smoothed(22, [(10, 1.0), (11, 1.0)])
    conv2_b[22] = -0.02
    smoothed(23, [(10, 1.0), (11, 1.0)])
    conv2_b[23] = -0.06
    smoothed(24, [(2, -0.5), (3, -0.5), (4, -0.5), (5, -0.5)])
    conv2_b[24] = 0.03
    smoothed(25, [(10, -1.0), (11, -1.0)])
    conv2_b[25] = 0.02
    smoothed(26, [(0, 1.0)])
    conv2_b[26] = -0.25
    smoothed(27, [(1, 1.0)])
    conv2_b[27] = -0.25
    smoothed(28, [(2, 0.5), (3, 0.5), (4, 0.5), (5, 0.5)])
    conv2_b[28] = -0.12
    smoothed(29, [(2, -0.5), (3, -0.5), (4, -0.5), (5, -0.5)])
    conv2_b[29] = 0.06
    smoothed(30, [(10, 1.0)])
    conv2_b[30] = -0.02
    smoothed(31, [(11, 1.0)])
    conv2_b[31] = -0.02

    # Lung-centred spatial weighting. Grid row 0 is the top and column 0
    # is image-left (the patient's right). Bottom and top-corner cells are
    # omitted to reduce padding, neck, abdomen, and marker influence.
    spatial = np.array([
        [0.00, 0.25, 0.25, 0.00],
        [0.60, 1.00, 1.00, 0.60],
        [0.80, 0.60, 0.60, 0.80],
        [0.00, 0.00, 0.00, 0.00],
    ], dtype=np.float32)

    # Initial classifier: opacity only. Brightness is positive and the
    # complementary darkness measurement is negative.
    for row in range(4):
        for col in range(4):
            index = row * 4 + col
            fc_w[0, 0 * 16 + index] = 2.0 * spatial[row, col]
            fc_w[0, 1 * 16 + index] = -1.0 * spatial[row, col]

    fc_b[0] = -2.0

    return {
        "conv1.weight": conv1_w,
        "conv1.bias": conv1_b,
        "conv2.weight": conv2_w,
        "conv2.bias": conv2_b,
        "fc.weight": fc_w,
        "fc.bias": fc_b,
    }
