# weights_examples_practice_final.py
import numpy as np
import math


def make_weights():
    """Two-scale detector for veiling of normal lung structural contrast."""
    conv1_weight = np.zeros((16, 1, 5, 5), dtype=np.float32)
    conv1_bias = np.zeros((16,), dtype=np.float32)
    conv2_weight = np.zeros((32, 16, 3, 3), dtype=np.float32)
    conv2_bias = np.zeros((32,), dtype=np.float32)
    fc_weight = np.zeros((1, 512), dtype=np.float32)

    # Unit-sum Gaussian map for the broader structural scale.
    gaussian_1d = np.array(
        [1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32
    ) / 16.0
    gaussian_2d = np.outer(gaussian_1d, gaussian_1d).astype(np.float32)
    conv1_weight[0, 0] = gaussian_2d

    # Fine/medium-scale Sobel derivatives on the original radiograph.
    sobel_x = np.array(
        [[1.0, 0.0, -1.0],
         [2.0, 0.0, -2.0],
         [1.0, 0.0, -1.0]],
        dtype=np.float32
    ) / 8.0
    sobel_y = sobel_x.T.copy()

    # Signed pairs preserve unsigned edge strength after ReLU.
    conv1_weight[6, 0, 1:4, 1:4] = sobel_x
    conv1_weight[7, 0, 1:4, 1:4] = -sobel_x
    conv1_weight[8, 0, 1:4, 1:4] = sobel_y
    conv1_weight[9, 0, 1:4, 1:4] = -sobel_y

    spatial_smoothing = np.array(
        [[1.0, 2.0, 1.0],
         [2.0, 4.0, 2.0],
         [1.0, 2.0, 1.0]],
        dtype=np.float32
    ) / 16.0

    # Average and spatially smooth the four fine/medium unsigned responses.
    for input_channel in (6, 7, 8, 9):
        conv2_weight[6, input_channel] = spatial_smoothing * 0.25

    # Broader signed derivatives of the smoothed, pooled intensity map.
    conv2_weight[23, 0] = sobel_x
    conv2_weight[24, 0] = -sobel_x
    conv2_weight[25, 0] = sobel_y
    conv2_weight[26, 0] = -sobel_y

    # Symmetric lung mask, normalized to sum to one.
    lung_mask = np.array(
        [[0.00, 0.00, 0.00, 0.00],
         [0.60, 0.80, 0.80, 0.60],
         [0.80, 0.45, 0.35, 0.80],
         [0.05, 0.00, 0.00, 0.05]],
        dtype=np.float32
    )
    lung_mask /= np.sum(lung_mask)

    # Less residual fine/medium structure means more pneumonia evidence.
    for row in range(4):
        for col in range(4):
            flat_index = 6 * 16 + row * 4 + col
            fc_weight[0, flat_index] = -100.0 * lung_mask[row, col]

    # Half-strength broader-scale contribution. After the second ReLU,
    # these four channels jointly represent unsigned broad derivative energy.
    for channel in (23, 24, 25, 26):
        for row in range(4):
            for col in range(4):
                flat_index = channel * 16 + row * 4 + col
                fc_weight[0, flat_index] = -6.25 * lung_mask[row, col]

    # Aggregate operating-point calibration; does not affect AUROC.
    fc_bias = np.array([2.9], dtype=np.float32)

    return {
        "conv1.weight": conv1_weight,
        "conv1.bias": conv1_bias,
        "conv2.weight": conv2_weight,
        "conv2.bias": conv2_bias,
        "fc.weight": fc_weight,
        "fc.bias": fc_bias,
    }
