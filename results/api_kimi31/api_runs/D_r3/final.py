# weights_examples_practice_final.py
import numpy as np
import math


def make_weights():
    """Hand-designed aeration, opacity, and rib-texture pneumonia detector."""
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float32)
    c1b = np.zeros((16,), dtype=np.float32)
    c2w = np.zeros((32, 16, 3, 3), dtype=np.float32)
    c2b = np.zeros((32,), dtype=np.float32)
    fcw = np.zeros((1, 512), dtype=np.float32)
    fcb = np.zeros((1,), dtype=np.float32)

    box = np.ones((5, 5), dtype=np.float32) / 25.0

    # Local mean, thresholded darkness, and thresholded brightness.
    c1w[0, 0] = box
    c1w[1, 0] = -box
    c1b[1] = 0.42
    c1w[2, 0] = -box
    c1b[2] = 0.22
    c1w[3, 0] = box
    c1b[3] = -0.35

    # Signed Sobel pairs; ReLU of the pair approximates unsigned gradients.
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

    # Local high-pass pair.
    lap = np.zeros((3, 3), dtype=np.float32)
    lap[1, 1] = 1.0
    lap[0, 1] = -0.25
    lap[2, 1] = -0.25
    lap[1, 0] = -0.25
    lap[1, 2] = -0.25
    c1w[8, 0, 1:4, 1:4] = lap
    c1w[9, 0, 1:4, 1:4] = -lap

    # Horizontal and vertical second-derivative pairs.
    c1w[10, 0, 2, 1] = -0.5
    c1w[10, 0, 2, 2] = 1.0
    c1w[10, 0, 2, 3] = -0.5
    c1w[11, 0] = -c1w[10, 0]

    c1w[12, 0, 1, 2] = -0.5
    c1w[12, 0, 2, 2] = 1.0
    c1w[12, 0, 3, 2] = -0.5
    c1w[13, 0] = -c1w[12, 0]

    # Diagonal-derivative pair.
    diag = np.zeros((3, 3), dtype=np.float32)
    diag[0, 0] = 0.25
    diag[2, 2] = 0.25
    diag[0, 2] = -0.25
    diag[2, 0] = -0.25
    c1w[14, 0, 1:4, 1:4] = diag
    c1w[15, 0, 1:4, 1:4] = -diag

    avg = np.ones((3, 3), dtype=np.float32) / 9.0

    def feature(channel, terms, bias=0.0):
        for source, scale in terms:
            c2w[channel, source] = avg * scale
        c2b[channel] = bias

    feature(0, [(0, 1.0)])
    feature(1, [(0, 1.0)], -0.30)
    feature(2, [(0, 1.0)], -0.45)
    feature(3, [(0, 1.0)], -0.60)
    feature(4, [(1, 1.0)])
    feature(5, [(2, 1.0)])
    feature(6, [(3, 1.0)])
    feature(7, [(4, 1.0), (5, 1.0)])
    feature(8, [(6, 1.0), (7, 1.0)])
    feature(9, [(8, 1.0), (9, 1.0)])
    feature(10, [(10, 1.0), (11, 1.0)])
    feature(11, [(12, 1.0), (13, 1.0)])
    feature(12, [(14, 1.0), (15, 1.0)])
    feature(13, [(4, 0.5), (5, 0.5), (6, 0.5), (7, 0.5)])
    feature(14, [(4, 0.5), (5, 0.5), (6, 0.5), (7, 0.5)], -0.08)

    # Retained smooth opacity: I - 0.35 - mean unsigned gradient.
    feature(
        15,
        [(0, 1.0), (4, -0.50), (5, -0.50),
         (6, -0.50), (7, -0.50)],
        -0.35
    )

    # Smooth darkness with an edge penalty.
    feature(
        16,
        [(0, -1.0), (4, -0.5), (5, -0.5),
         (6, -0.5), (7, -0.5)],
        0.38
    )

    # Reserved measurements; their fc weights remain zero.
    feature(
        17,
        [(0, 1.0), (4, -0.25), (5, -0.25),
         (6, -0.25), (7, -0.25)],
        -0.45
    )
    feature(18, [(0, -1.0)], 0.30)
    feature(19, [(12, 1.0), (13, 1.0)])
    feature(20, [(0, -0.10), (6, 1.0), (7, 1.0)])

    # Exposure-relative mixed-orientation texture, used by the final layer.
    feature(
        21,
        [(0, -0.10), (4, 0.5), (5, 0.5),
         (6, 0.5), (7, 0.5)]
    )

    feature(22, [(3, 1.0)])
    feature(23, [(0, 1.0), (6, -1.0), (7, -1.0)], -0.30)
    feature(24, [(1, -0.20), (6, 1.0), (7, 1.0)])

    # Broad intensity map with a small upper-lung contribution.
    lung = np.array(
        [[0.10, 0.20, 0.20, 0.10],
         [0.55, 1.00, 1.00, 0.55],
         [0.70, 1.00, 1.00, 0.70],
         [0.00, 0.00, 0.00, 0.00]],
        dtype=np.float32
    )

    # Conservative central lung map for darkness and texture.
    core = np.array(
        [[0.00, 0.00, 0.00, 0.00],
         [0.15, 0.80, 0.80, 0.15],
         [0.20, 1.00, 1.00, 0.20],
         [0.00, 0.00, 0.00, 0.00]],
        dtype=np.float32
    )

    # Central reference tissues for approximate exposure normalization.
    reference = np.array(
        [[0.00, 0.25, 0.25, 0.00],
         [0.00, 0.00, 0.00, 0.00],
         [0.00, 0.00, 0.00, 0.00],
         [0.00, 0.50, 0.50, 0.00]],
        dtype=np.float32
    )

    # Additional lower-lung opacity weighting.
    lower = np.array(
        [[0.00, 0.00, 0.00, 0.00],
         [0.00, 0.00, 0.00, 0.00],
         [0.30, 1.00, 1.00, 0.30],
         [0.00, 0.00, 0.00, 0.00]],
        dtype=np.float32
    )

    lung /= lung.sum()
    core /= core.sum()
    reference /= reference.sum()
    lower /= lower.sum()

    def add_map(channel, grid):
        first = channel * 16
        fcw[0, first:first + 16] += grid.reshape(16)

    # Lung opacity relative to reference tissues.
    add_map(0, 10.0 * (lung - reference))

    # Aerated lung and retained pulmonary markings argue against pneumonia.
    add_map(4, -12.0 * core)
    add_map(5, -4.0 * core)
    add_map(8, -8.0 * core)
    add_map(16, -6.0 * core)
    add_map(21, -12.0 * core)

    # Diffuse smooth opacity plus additional lower-zone sensitivity.
    add_map(15, 3.0 * core)
    add_map(15, 6.0 * lower)

    fcb[0] = -0.55

    return {
        "conv1.weight": c1w,
        "conv1.bias": c1b,
        "conv2.weight": c2w,
        "conv2.bias": c2b,
        "fc.weight": fcw,
        "fc.bias": fcb,
    }
