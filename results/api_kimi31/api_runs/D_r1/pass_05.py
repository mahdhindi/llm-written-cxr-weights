# weights_examples_practice_v5.py
import numpy as np
import math


def make_weights():
    """First-derivative lung-structure ablation."""
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float32)
    c1b = np.zeros((16,), dtype=np.float32)
    c2w = np.zeros((32, 16, 3, 3), dtype=np.float32)
    c2b = np.zeros((32,), dtype=np.float32)
    fcw = np.zeros((1, 512), dtype=np.float32)

    # Positive and negative parts of smoothed horizontal and vertical Sobel
    # derivatives. ReLU after conv1 turns each pair into unsigned responses.
    sobel_x = np.array(
        [[1.0, 0.0, -1.0],
         [2.0, 0.0, -2.0],
         [1.0, 0.0, -1.0]], dtype=np.float32
    ) / 8.0
    sobel_y = sobel_x.T.copy()
    c1w[6, 0, 1:4, 1:4] = sobel_x
    c1w[7, 0, 1:4, 1:4] = -sobel_x
    c1w[8, 0, 1:4, 1:4] = sobel_y
    c1w[9, 0, 1:4, 1:4] = -sobel_y

    # Average the four unsigned responses at a slightly broader spatial scale.
    smooth = np.array(
        [[1.0, 2.0, 1.0],
         [2.0, 4.0, 2.0],
         [1.0, 2.0, 1.0]], dtype=np.float32
    ) / 16.0
    for in_channel in (6, 7, 8, 9):
        c2w[6, in_channel] = smooth * 0.25

    # Symmetric chest mask: apices/shoulders, mediastinum and diaphragm corners
    # are suppressed; the two central rows carry essentially all the weight.
    lung = np.array(
        [[0.00, 0.00, 0.00, 0.00],
         [0.60, 0.80, 0.80, 0.60],
         [0.80, 0.45, 0.35, 0.80],
         [0.05, 0.00, 0.00, 0.05]], dtype=np.float32
    )
    lung /= np.sum(lung)

    for row in range(4):
        for col in range(4):
            fcw[0, 6 * 16 + row * 4 + col] = -100.0 * lung[row, col]

    # Crisp structural contrast is evidence against pneumonia.
    fcb = np.array([1.5], dtype=np.float32)

    return {
        "conv1.weight": c1w,
        "conv1.bias": c1b,
        "conv2.weight": c2w,
        "conv2.bias": c2b,
        "fc.weight": fcw,
        "fc.bias": fcb,
    }
