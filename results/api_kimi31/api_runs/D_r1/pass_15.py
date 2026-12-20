# weights_examples_practice_v15.py
import numpy as np
import math


def make_weights():
    """Coarser, smoothed derivative measure of residual lung architecture."""
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float32)
    c1b = np.zeros((16,), dtype=np.float32)
    c2w = np.zeros((32, 16, 3, 3), dtype=np.float32)
    c2b = np.zeros((32,), dtype=np.float32)
    fcw = np.zeros((1, 512), dtype=np.float32)

    # Suppress fine acquisition noise before measuring structure.
    g = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32) / 16.0
    c1w[0, 0] = np.outer(g, g).astype(np.float32)

    # Derivatives are now taken on the pooled, smoothed feature map, giving a
    # substantially broader effective scale than derivatives on the input.
    sobel_x = np.array(
        [[1.0, 0.0, -1.0],
         [2.0, 0.0, -2.0],
         [1.0, 0.0, -1.0]], dtype=np.float32
    ) / 8.0
    sobel_y = sobel_y = sobel_x.T.copy()
    c2w[23, 0] = sobel_x
    c2w[24, 0] = -sobel_x
    c2w[25, 0] = sobel_y
    c2w[26, 0] = -sobel_y

    lung = np.array(
        [[0.00, 0.00, 0.00, 0.00],
         [0.60, 0.80, 0.80, 0.60],
         [0.80, 0.45, 0.35, 0.80],
         [0.05, 0.00, 0.00, 0.05]], dtype=np.float32
    )
    lung /= np.sum(lung)

    # Each channel is one sign of one directional derivative; average all four.
    for channel in (23, 24, 25, 26):
        for row in range(4):
            for col in range(4):
                fcw[0, channel * 16 + row * 4 + col] = (
                    -12.5 * lung[row, col]
                )

    fcb = np.array([1.5], dtype=np.float32)

    return {
        "conv1.weight": c1w,
        "conv1.bias": c1b,
        "conv2.weight": c2w,
        "conv2.bias": c2b,
        "fc.weight": fcw,
        "fc.bias": fcb,
    }
