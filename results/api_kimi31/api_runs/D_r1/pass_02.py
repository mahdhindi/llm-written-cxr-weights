# weights_examples_practice_v2.py
import numpy as np
import math


def make_weights():
    """Opacity detector revised to reward abnormal lung structure."""
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float32)
    c1b = np.zeros((16,), dtype=np.float32)
    c2w = np.zeros((32, 16, 3, 3), dtype=np.float32)
    c2b = np.zeros((32,), dtype=np.float32)
    fcw = np.zeros((1, 512), dtype=np.float32)

    g = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32) / 16.0
    gaussian = np.outer(g, g).astype(np.float32)
    box = np.ones((5, 5), dtype=np.float32) / 25.0

    c1w[0, 0] = gaussian
    c1w[1, 0] = box
    c1w[2, 0] = -gaussian
    c1b[2] = 1.0
    c1w[3, 0] = gaussian
    c1b[3] = -0.30
    c1w[4, 0] = -gaussian
    c1b[4] = 0.55
    c1w[5, 0] = -gaussian
    c1b[5] = 0.35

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

    dog = gaussian - box
    c1w[10, 0] = dog
    c1w[11, 0] = -dog

    smooth3 = np.array([1.0, 2.0, 1.0], dtype=np.float32) / 4.0
    second3 = np.array([1.0, -2.0, 1.0], dtype=np.float32)
    dxx = np.outer(smooth3, second3)
    dyy = np.outer(second3, smooth3)
    c1w[12, 0, 1:4, 1:4] = dxx
    c1w[13, 0, 1:4, 1:4] = -dxx
    c1w[14, 0, 1:4, 1:4] = dyy
    c1w[15, 0, 1:4, 1:4] = -dyy

    s = np.array(
        [[1.0, 2.0, 1.0],
         [2.0, 4.0, 2.0],
         [1.0, 2.0, 1.0]], dtype=np.float32
    ) / 16.0

    def smooth(out_channel, in_channel, scale=1.0):
        c2w[out_channel, in_channel] = s * np.float32(scale)

    for out_channel, in_channel in enumerate(range(6)):
        smooth(out_channel, in_channel)

    for in_channel in (6, 7, 8, 9):
        smooth(6, in_channel, 0.25)
    for in_channel in (6, 7):
        smooth(7, in_channel, 0.5)
    for in_channel in (8, 9):
        smooth(8, in_channel, 0.5)

    smooth(9, 10, 0.5)
    smooth(9, 11, 0.5)
    smooth(10, 10)
    smooth(11, 11)
    smooth(12, 12, 0.5)
    smooth(12, 13, 0.5)
    smooth(13, 14, 0.5)
    smooth(13, 15, 0.5)

    smooth(15, 0)
    c2b[15] = -0.45

    smooth(16, 0)
    for in_channel in (6, 7, 8, 9):
        smooth(16, in_channel, -0.50)
    c2b[16] = -0.20

    smooth(17, 5)
    c2b[17] = -0.12
    smooth(18, 3)
    c2b[18] = -0.12
    for in_channel in (6, 7, 8, 9):
        smooth(19, in_channel, 0.25)
    c2b[19] = -0.08
    smooth(20, 10, 0.5)
    smooth(20, 11, 0.5)
    c2b[20] = -0.03

    lung = np.array(
        [[0.00, 0.00, 0.00, 0.00],
         [0.60, 0.80, 0.80, 0.60],
         [0.80, 0.45, 0.35, 0.80],
         [0.05, 0.00, 0.00, 0.05]], dtype=np.float32
    )
    lung /= np.sum(lung)

    # Raw brightness is reduced; structural lung abnormalities now contribute
    # positively instead of being treated solely as evidence of normality.
    coefficients = {
        0: 2.0,
        1: 0.0,
        3: 0.5,
        4: -0.5,
        5: -2.0,
        6: 12.0,
        8: 4.0,
        9: 20.0,
        15: 1.0,
        16: 1.0,
        17: -1.0,
        18: 0.5,
        19: 4.0,
    }

    for channel, coefficient in coefficients.items():
        for row in range(4):
            for col in range(4):
                fcw[0, channel * 16 + row * 4 + col] = (
                    np.float32(coefficient) * lung[row, col]
                )

    fcb = np.array([-2.40], dtype=np.float32)

    return {
        "conv1.weight": c1w,
        "conv1.bias": c1b,
        "conv2.weight": c2w,
        "conv2.bias": c2b,
        "fc.weight": fcw,
        "fc.bias": fcb,
    }
