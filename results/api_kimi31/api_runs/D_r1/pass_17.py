# weights_examples_practice_v17.py
import numpy as np
import math


def make_weights():
    """Two-scale lung veiling with moderately increased perihilar weighting."""
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float32)
    c1b = np.zeros((16,), dtype=np.float32)
    c2w = np.zeros((32, 16, 3, 3), dtype=np.float32)
    c2b = np.zeros((32,), dtype=np.float32)
    fcw = np.zeros((1, 512), dtype=np.float32)

    sobel_x = np.array(
        [[1.0, 0.0, -1.0],
         [2.0, 0.0, -2.0],
         [1.0, 0.0, -1.0]], dtype=np.float32
    ) / 8.0
    sobel_y = sobel_x.T.copy()

    # Fine/medium unsigned derivative energy.
    c1w[6, 0, 1:4, 1:4] = sobel_x
    c1w[7, 0, 1:4, 1:4] = -sobel_x
    c1w[8, 0, 1:4, 1:4] = sobel_y
    c1w[9, 0, 1:4, 1:4] = -sobel_y

    # Smooth intensity map used only to form the broader derivative scale.
    g = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32) / 16.0
    c1w[0, 0] = np.outer(g, g).astype(np.float32)

    smooth = np.array(
        [[1.0, 2.0, 1.0],
         [2.0, 4.0, 2.0],
         [1.0, 2.0, 1.0]], dtype=np.float32
    ) / 16.0
    for in_channel in (6, 7, 8, 9):
        c2w[6, in_channel] = smooth * 0.25

    c2w[23, 0] = sobel_x
    c2w[24, 0] = -sobel_x
    c2w[25, 0] = sobel_y
    c2w[26, 0] = -sobel_y

    # Perihilar cells are increased, but every originally used lung cell keeps
    # nonzero weight and the mask remains exactly left-right symmetric.
    lung = np.array(
        [[0.00, 0.00, 0.00, 0.00],
         [0.50, 1.00, 1.00, 0.50],
         [0.70, 0.60, 0.50, 0.70],
         [0.05, 0.00, 0.00, 0.05]], dtype=np.float32
    )
    lung /= np.sum(lung)

    for row in range(4):
        for col in range(4):
            fcw[0, 6 * 16 + row * 4 + col] = -100.0 * lung[row, col]

    for channel in (23, 24, 25, 26):
        for row in range(4):
            for col in range(4):
                fcw[0, channel * 16 + row * 4 + col] = (
                    -6.25 * lung[row, col]
                )

    fcb = np.array([2.1], dtype=np.float32)

    return {
        "conv1.weight": c1w,
        "conv1.bias": c1b,
        "conv2.weight": c2w,
        "conv2.bias": c2b,
        "fc.weight": fcw,
        "fc.bias": fcb,
    }
