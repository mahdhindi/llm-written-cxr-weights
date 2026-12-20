# weights_examples_practice_v1.py
import numpy as np
import math


def make_weights():
    """Hand-designed opacity, residual-air, and lung-texture detector."""
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float32)
    c1b = np.zeros((16,), dtype=np.float32)
    c2w = np.zeros((32, 16, 3, 3), dtype=np.float32)
    c2b = np.zeros((32,), dtype=np.float32)
    fcw = np.zeros((1, 512), dtype=np.float32)

    # Separable, unit-sum five-tap binomial smoothing kernel.
    g = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32) / 16.0
    gaussian = np.outer(g, g).astype(np.float32)
    box = np.ones((5, 5), dtype=np.float32) / 25.0

    # Low-frequency intensity and several fixed intensity thresholds.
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

    # Smoothed Sobel derivatives, embedded in the 5 x 5 kernels.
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

    # Signed fine-scale bandpass responses.
    dog = gaussian - box
    c1w[10, 0] = dog
    c1w[11, 0] = -dog

    # Smoothed second derivatives. Their positive and negative parts
    # together describe curved rib/vessel contrast without signed cancellation.
    smooth3 = np.array([1.0, 2.0, 1.0], dtype=np.float32) / 4.0
    second3 = np.array([1.0, -2.0, 1.0], dtype=np.float32)
    dxx = np.outer(smooth3, second3)
    dyy = np.outer(second3, smooth3)
    c1w[12, 0, 1:4, 1:4] = dxx
    c1w[13, 0, 1:4, 1:4] = -dxx
    c1w[14, 0, 1:4, 1:4] = dyy
    c1w[15, 0, 1:4, 1:4] = -dyy

    # Unit-sum 3 x 3 spatial smoothing at the second convolution.
    s = np.array(
        [[1.0, 2.0, 1.0],
         [2.0, 4.0, 2.0],
         [1.0, 2.0, 1.0]], dtype=np.float32
    ) / 16.0

    def smooth(out_channel, in_channel, scale=1.0):
        c2w[out_channel, in_channel] = s * np.float32(scale)

    # Direct smoothed intensity and darkness representations.
    for out_channel, in_channel in enumerate(range(6)):
        smooth(out_channel, in_channel)

    # Unsigned first-derivative energy and its directional components.
    for in_channel in (6, 7, 8, 9):
        smooth(6, in_channel, 0.25)
    for in_channel in (6, 7):
        smooth(7, in_channel, 0.5)
    for in_channel in (8, 9):
        smooth(8, in_channel, 0.5)

    # Fine bandpass energy and its two signed components.
    smooth(9, 10, 0.5)
    smooth(9, 11, 0.5)
    smooth(10, 10)
    smooth(11, 11)

    # Axis-directed second-derivative energies.
    smooth(12, 12, 0.5)
    smooth(12, 13, 0.5)
    smooth(13, 14, 0.5)
    smooth(13, 15, 0.5)

    # Channel 14 is deliberately unused: it would only duplicate edge energy.

    # Strong local brightness.
    smooth(15, 0)
    c2b[15] = -0.45

    # Smooth brightness with unsigned edge energy subtracted. This favours
    # spatially sustained opacity rather than an isolated high-contrast edge.
    smooth(16, 0)
    for in_channel in (6, 7, 8, 9):
        smooth(16, in_channel, -0.50)
    c2b[16] = -0.20

    # Additional, more selective nonlinear versions of the primitive maps.
    smooth(17, 5)
    c2b[17] = -0.12       # Particularly deep residual air space.
    smooth(18, 3)
    c2b[18] = -0.12       # Strong bright excess.
    for in_channel in (6, 7, 8, 9):
        smooth(19, in_channel, 0.25)
    c2b[19] = -0.08       # Strong first-order structure.
    smooth(20, 10, 0.5)
    smooth(20, 11, 0.5)
    c2b[20] = -0.03       # Strong fine bandpass structure.

    # Channels 21--31 remain exactly zero.

    # Lung-region weighting over the 4 x 4 adaptive-pooling grid.
    # Rows are superior to inferior; columns are image-left to image-right.
    lung = np.array(
        [[0.00, 0.00, 0.00, 0.00],
         [0.60, 0.80, 0.80, 0.60],
         [0.80, 0.45, 0.35, 0.80],
         [0.05, 0.00, 0.00, 0.05]], dtype=np.float32
    )
    lung /= np.sum(lung)

    # Positive coefficients encode opacity; negative coefficients encode
    # residual dark air space or conspicuous normal rib/fine-edge contrast.
    coefficients = {
        0: 5.0,     # Gaussian mean intensity
        1: 1.0,     # Broader mean intensity
        3: 1.5,     # Bright excess above 0.30
        4: -1.5,    # Darkness below 0.55
        5: -4.0,    # Deep darkness below 0.35
        6: -3.0,    # Total edge energy
        8: -1.0,    # Extra vertical-edge/rib-contrast term
        9: -1.0,    # Fine bandpass energy
        15: 1.5,    # Strong smoothed brightness
        16: 2.0,    # Brightness after edge subtraction
        17: -2.0,   # Particularly deep residual air
        18: 1.0,    # Strong bright excess
        19: -1.0,   # Strong edge structure
    }

    for channel, coefficient in coefficients.items():
        for row in range(4):
            for col in range(4):
                flat_index = channel * 16 + row * 4 + col
                fcw[0, flat_index] = np.float32(coefficient) * lung[row, col]

    fcb = np.array([-1.60], dtype=np.float32)

    return {
        "conv1.weight": c1w,
        "conv1.bias": c1b,
        "conv2.weight": c2w,
        "conv2.bias": c2b,
        "fc.weight": fcw,
        "fc.bias": fcb,
    }
