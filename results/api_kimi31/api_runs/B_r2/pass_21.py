# weights_zeroshot.py
import numpy as np
import math


def make_weights():
    """Hand-designed pulmonary fine-detail preservation detector."""

    def gaussian(sigma):
        x = np.arange(5, dtype=np.float64) - 2.0
        v = np.exp(-(x * x) / (2.0 * sigma * sigma))
        g = np.outer(v, v)
        return g / g.sum()

    # conv1
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float64)
    c1b = np.zeros(16, dtype=np.float64)

    G = gaussian(1.15)
    A = np.ones((5, 5), dtype=np.float64) / 25.0

    # Broad intensity.
    c1w[0, 0] = G
    c1w[1, 0] = A

    # Thresholded soft-tissue and dense-tissue responses.
    c1w[2, 0] = G
    c1b[2] = -0.28
    c1w[3, 0] = G
    c1b[3] = -0.45

    # Thresholded darkness responses.
    c1w[4, 0] = -G
    c1b[4] = 0.20
    c1w[5, 0] = -G
    c1b[5] = 0.07

    # Active bright and dark fine center-surround responses.
    DoG = 4.0 * (gaussian(0.60) - gaussian(1.35))
    c1w[6, 0] = DoG
    c1w[7, 0] = -DoG

    # Paired oriented derivatives.
    dx = np.zeros((5, 5), dtype=np.float64)
    dx[:] = np.array([-2.0, -1.0, 0.0, 1.0, 2.0]) / 30.0
    dy = dx.T.copy()

    c1w[8, 0] = dx
    c1w[9, 0] = -dx
    c1w[10, 0] = dy
    c1w[11, 0] = -dy

    d1 = (dx + dy) / math.sqrt(2.0)
    d2 = (dx - dy) / math.sqrt(2.0)
    c1w[12, 0] = d1
    c1w[13, 0] = -d1
    c1w[14, 0] = d2
    c1w[15, 0] = -d2

    # conv2
    c2w = np.zeros((32, 16, 3, 3), dtype=np.float64)
    c2b = np.zeros(32, dtype=np.float64)
    avg3 = np.ones((3, 3), dtype=np.float64) / 9.0

    def average_channel(out_channel, in_channel, scale=1.0):
        c2w[out_channel, in_channel] = scale * avg3

    average_channel(0, 0)
    average_channel(1, 1)
    average_channel(2, 2)
    average_channel(3, 3)
    average_channel(4, 4)
    average_channel(5, 5)

    # Isotropic unsigned gradient energy.
    for i in range(8, 16):
        c2w[6, i] = 0.25 * avg3

    # Separate active averages of bright and dark fine detail.
    average_channel(7, 6)
    average_channel(8, 7)

    # Combined fine contrast.
    average_channel(9, 6)
    c2w[9, 7] += avg3

    # Orientation-specific edge magnitudes.
    c2w[10, 8] = 0.5 * avg3
    c2w[10, 9] = 0.5 * avg3
    c2w[11, 10] = 0.5 * avg3
    c2w[11, 11] = 0.5 * avg3
    for i in range(12, 16):
        c2w[12, i] = 0.25 * avg3

    # Further pooled density thresholds.
    average_channel(13, 0)
    c2b[13] = -0.35
    average_channel(14, 0)
    c2b[14] = -0.55

    # Broader center-surround intensity contrast.
    center_surround = -np.ones((3, 3), dtype=np.float64) / 8.0
    center_surround[1, 1] = 1.0
    c2w[15, 0] = 4.0 * center_surround
    c2w[16, 0] = -4.0 * center_surround

    # Alternative pooled darkness thresholds.
    average_channel(17, 0, scale=-1.0)
    c2b[17] = 0.28
    average_channel(18, 0, scale=-1.0)
    c2b[18] = 0.12

    average_channel(19, 1)

    # Anatomical readout.
    fcw = np.zeros((1, 512), dtype=np.float64)

    lung = np.array([
        [0.00, 0.25, 0.25, 0.00],
        [0.08, 1.00, 1.00, 0.08],
        [0.08, 1.00, 0.85, 0.08],
        [0.00, 0.35, 0.30, 0.00],
    ], dtype=np.float64)
    lung = lung / lung.sum()

    # Loss of bright and dark fine pulmonary detail raises the logit.
    for r in range(4):
        for c in range(4):
            w = lung[r, c]
            fcw[0, 7 * 16 + r * 4 + c] = -35.0 * w
            fcw[0, 8 * 16 + r * 4 + c] = -15.0 * w

    fcb = np.array([2.55], dtype=np.float64)

    return {
        "conv1.weight": c1w,
        "conv1.bias": c1b,
        "conv2.weight": c2w,
        "conv2.bias": c2b,
        "fc.weight": fcw,
        "fc.bias": fcb,
    }
