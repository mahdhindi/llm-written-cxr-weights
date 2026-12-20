# weights_examples_practice_v1.py
import numpy as np
import math


def make_weights():
    """Hand-designed intensity, aeration, opacity, and texture features."""
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float32)
    c1b = np.zeros((16,), dtype=np.float32)
    c2w = np.zeros((32, 16, 3, 3), dtype=np.float32)
    c2b = np.zeros((32,), dtype=np.float32)
    fcw = np.zeros((1, 512), dtype=np.float32)
    fcb = np.zeros((1,), dtype=np.float32)

    box = np.ones((5, 5), dtype=np.float32) / 25.0

    # Local mean and thresholded dark/bright responses.
    c1w[0, 0] = box
    c1w[1, 0] = -box
    c1b[1] = 0.42
    c1w[2, 0] = -box
    c1b[2] = 0.22
    c1w[3, 0] = box
    c1b[3] = -0.35

    # Central 3x3 Sobel kernels embedded in the 5x5 filters.
    sobel_x = np.array(
        [[-1.0, 0.0, 1.0],
         [-2.0, 0.0, 2.0],
         [-1.0, 0.0, 1.0]], dtype=np.float32
    ) / 8.0
    sobel_y = sobel_x.T.copy()

    c1w[4, 0, 1:4, 1:4] = sobel_x
    c1w[5, 0, 1:4, 1:4] = -sobel_x
    c1w[6, 0, 1:4, 1:4] = sobel_y
    c1w[7, 0, 1:4, 1:4] = -sobel_y

    # Centre-minus-cardinal-neighbours high-pass filter.
    lap = np.zeros((3, 3), dtype=np.float32)
    lap[1, 1] = 1.0
    lap[0, 1] = -0.25
    lap[2, 1] = -0.25
    lap[1, 0] = -0.25
    lap[1, 2] = -0.25
    c1w[8, 0, 1:4, 1:4] = lap
    c1w[9, 0, 1:4, 1:4] = -lap

    # Second derivatives: rib-like bright/dark ridges in either orientation.
    c1w[10, 0, 2, 1] = -0.5
    c1w[10, 0, 2, 2] = 1.0
    c1w[10, 0, 2, 3] = -0.5
    c1w[11, 0] = -c1w[10, 0]

    c1w[12, 0, 1, 2] = -0.5
    c1w[12, 0, 2, 2] = 1.0
    c1w[12, 0, 3, 2] = -0.5
    c1w[13, 0] = -c1w[12, 0]

    # Diagonal derivative pair.
    diag = np.zeros((3, 3), dtype=np.float32)
    diag[0, 0] = 0.25
    diag[0, 2] = -0.25
    diag[2, 0] = -0.25
    diag[2, 2] = 0.25
    c1w[14, 0, 1:4, 1:4] = diag
    c1w[15, 0, 1:4, 1:4] = -diag

    avg = np.ones((3, 3), dtype=np.float32) / 9.0

    def average_into(out_channel, terms, bias=0.0):
        for in_channel, scale in terms:
            c2w[out_channel, in_channel] = avg * scale
        c2b[out_channel] = bias

    # Smoothed intensity and soft threshold responses.
    average_into(0, [(0, 1.0)])
    average_into(1, [(0, 1.0)], bias=-0.30)
    average_into(2, [(0, 1.0)], bias=-0.45)
    average_into(3, [(0, 1.0)], bias=-0.60)
    average_into(4, [(1, 1.0)])
    average_into(5, [(2, 1.0)])
    average_into(6, [(3, 1.0)])

    # Unsigned local derivative and contrast measurements.
    average_into(7, [(4, 1.0), (5, 1.0)])
    average_into(8, [(6, 1.0), (7, 1.0)])
    average_into(9, [(8, 1.0), (9, 1.0)])
    average_into(10, [(10, 1.0), (11, 1.0)])
    average_into(11, [(12, 1.0), (13, 1.0)])
    average_into(12, [(14, 1.0), (15, 1.0)])

    # Mean unsigned directional gradient, then a noise-suppressed version.
    average_into(13, [(4, 0.5), (5, 0.5), (6, 0.5), (7, 0.5)])
    average_into(14, [(4, 0.5), (5, 0.5), (6, 0.5), (7, 0.5)],
                 bias=-0.08)

    # Smooth bright: I - 0.35 - 1.5 * mean_unsigned_gradient.
    average_into(
        15,
        [(0, 1.0), (4, -0.75), (5, -0.75),
         (6, -0.75), (7, -0.75)],
        bias=-0.35
    )

    # Smooth dark: 0.38 - I - mean_unsigned_gradient.
    average_into(
        16,
        [(0, -1.0), (4, -0.5), (5, -0.5),
         (6, -0.5), (7, -0.5)],
        bias=0.38
    )

    # More conservative smooth opacity response.
    average_into(
        17,
        [(0, 1.0), (4, -0.25), (5, -0.25),
         (6, -0.25), (7, -0.25)],
        bias=-0.45
    )

    # Reserved alternative measurements.
    average_into(18, [(0, -1.0)], bias=0.30)
    average_into(19, [(12, 1.0), (13, 1.0)])
    average_into(
        20,
        [(0, -0.20), (4, 0.5), (5, 0.5),
         (6, 0.5), (7, 0.5)]
    )
    average_into(
        21,
        [(0, -0.10), (4, 0.5), (5, 0.5),
         (6, 0.5), (7, 0.5)]
    )
    average_into(22, [(3, 1.0)])

    # Anatomical weighting on the 4x4 pooled grid.
    # Rows 1 and 2 contain most of the lung fields.
    lung = np.array(
        [[0.10, 0.20, 0.20, 0.10],
         [0.55, 1.00, 1.00, 0.55],
         [0.70, 1.00, 1.00, 0.70],
         [0.00, 0.00, 0.00, 0.00]],
        dtype=np.float32
    )

    # Reduced outer-column weight for dark/texture features because black
    # padding bars otherwise produce very strong dark responses.
    core = np.array(
        [[0.00, 0.00, 0.00, 0.00],
         [0.15, 0.80, 0.80, 0.15],
         [0.20, 1.00, 1.00, 0.20],
         [0.00, 0.00, 0.00, 0.00]],
        dtype=np.float32
    )

    # Central neck/mediastinal and upper-abdominal exposure reference.
    reference = np.array(
        [[0.00, 0.25, 0.25, 0.00],
         [0.00, 0.00, 0.00, 0.00],
         [0.00, 0.00, 0.00, 0.00],
         [0.00, 0.50, 0.50, 0.00]],
        dtype=np.float32
    )

    lung /= lung.sum()
    core /= core.sum()
    reference /= reference.sum()

    def add_map(channel, grid):
        start = channel * 16
        fcw[0, start:start + 16] += grid.reshape(16)

    # Opacity relative to within-image bright reference tissues.
    add_map(0, 10.0 * (lung - reference))

    # Dark aerated lung and fine dark regions argue against pneumonia.
    add_map(4, -12.0 * core)
    add_map(5, -4.0 * core)

    # Strong rib/vascular texture is modest evidence for aerated lung.
    add_map(13, -8.0 * core)

    # Spatially smooth opacity argues for pneumonia; smooth darkness against.
    add_map(15, 6.0 * core)
    add_map(16, -6.0 * core)

    # Initial operating-point calibration.
    fcb[0] = 1.20

    return {
        "conv1.weight": c1w,
        "conv1.bias": c1b,
        "conv2.weight": c2w,
        "conv2.bias": c2b,
        "fc.weight": fcw,
        "fc.bias": fcb,
    }
