# weights_examples_practice_v11.py
import numpy as np
import math


def make_weights():
    """Smoothed second-derivative lung-architecture detector."""
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float32)
    c1b = np.zeros((16,), dtype=np.float32)
    c2w = np.zeros((32, 16, 3, 3), dtype=np.float32)
    c2b = np.zeros((32,), dtype=np.float32)
    fcw = np.zeros((1, 512), dtype=np.float32)

    # Smoothed second derivatives: zero response to constant or linear intensity,
    # positive/negative response to curved local bright-dark structure.
    smooth3 = np.array([1.0, 2.0, 1.0], dtype=np.float32) / 4.0
    second3 = np.array([1.0, -2.0, 1.0], dtype=np.float32)
    dxx = np.outer(smooth3, second3).astype(np.float32)
    dyy = np.outer(second3, smooth3).astype(np.float32)

    c1w[12, 0, 1:4, 1:4] = dxx
    c1w[13, 0, 1:4, 1:4] = -dxx
    c1w[14, 0, 1:4, 1:4] = dyy
    c1w[15, 0, 1:4, 1:4] = -dyy

    smooth = np.array(
        [[1.0, 2.0, 1.0],
         [2.0, 4.0, 2.0],
         [1.0, 2.0, 1.0]], dtype=np.float32
    ) / 16.0

    # Average the unsigned horizontal and vertical second-derivative responses.
    for in_channel in (12, 13, 14, 15):
        c2w[22, in_channel] = smooth * 0.25

    lung = np.array(
        [[0.00, 0.00, 0.00, 0.00],
         [0.60, 0.80, 0.80, 0.60],
         [0.80, 0.45, 0.35, 0.80],
         [0.05, 0.00, 0.00, 0.05]], dtype=np.float32
    )
    lung /= np.sum(lung)

    for row in range(4):
        for col in range(4):
            fcw[0, 22 * 16 + row * 4 + col] = -20.0 * lung[row, col]

    fcb = np.array([1.0], dtype=np.float32)

    return {
        "conv1.weight": c1w,
        "conv1.bias": c1b,
        "conv2.weight": c2w,
        "conv2.bias": c2b,
        "fc.weight": fcw,
        "fc.bias": fcb,
    }
