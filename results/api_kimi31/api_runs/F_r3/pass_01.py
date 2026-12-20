# weights_diag_v1.py
import numpy as np
import math


def make_weights():
    """Return hand-designed weights for the WrittenCNN architecture."""
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float32)
    c1b = np.zeros((16,), dtype=np.float32)
    c2w = np.zeros((32, 16, 3, 3), dtype=np.float32)
    c2b = np.zeros((32,), dtype=np.float32)
    fcw = np.zeros((1, 512), dtype=np.float32)
    fcb = np.zeros((1,), dtype=np.float32)

    # ---------- conv1: local intensity, signed edges, and fine texture ----------

    box = np.ones((5, 5), dtype=np.float32) / 25.0
    g1 = np.array([1.0, 2.0, 3.0, 2.0, 1.0], dtype=np.float32)
    gauss = np.outer(g1, g1) / 81.0

    # 0: local mean intensity.
    c1w[0, 0] = box

    # 1: positive intensity above 0.30.
    c1w[1, 0] = box
    c1b[1] = -0.30

    # 2: darkness below 0.30.
    c1w[2, 0] = -box
    c1b[2] = 0.30

    # Embedded 3x3 Sobel-like derivatives.
    gx = np.zeros((5, 5), dtype=np.float32)
    gx[1:4, 1:4] = np.array(
        [[1.0, 0.0, -1.0],
         [2.0, 0.0, -2.0],
         [1.0, 0.0, -1.0]], dtype=np.float32
    ) / 8.0
    gy = gx.T

    # 3/4: opposite-signed horizontal derivatives (vertical edges).
    c1w[3, 0] = gx
    c1w[4, 0] = -gx

    # 5/6: opposite-signed vertical derivatives (horizontal edges).
    c1w[5, 0] = gy
    c1w[6, 0] = -gy

    # 7/8: opposite-signed diagonal derivatives.
    gd = np.zeros((5, 5), dtype=np.float32)
    gd[1:4, 1:4] = np.array(
        [[2.0, 1.0, 0.0],
         [1.0, 0.0, -1.0],
         [0.0, -1.0, -2.0]], dtype=np.float32
    ) / 6.0
    c1w[7, 0] = gd
    c1w[8, 0] = -gd

    # 9/10: opposite-signed center-surround responses.
    lap = np.zeros((5, 5), dtype=np.float32)
    lap[1:4, 1:4] = 1.0 / 8.0
    lap[2, 2] = -1.0
    c1w[9, 0] = lap
    c1w[10, 0] = -lap

    # 11: unsmoothed sampled intensity.
    c1w[11, 0, 2, 2] = 1.0

    # 12: stronger brightness threshold, above 0.50.
    c1w[12, 0] = box
    c1b[12] = -0.50

    # 13: deep darkness below 0.18.
    c1w[13, 0] = -box
    c1b[13] = 0.18

    # 14/15: opposite-signed, slightly broader difference-of-Gaussians.
    dog = box - gauss
    c1w[14, 0] = dog
    c1w[15, 0] = -dog

    # ---------- Helpers for conv2 ----------

    avg3 = np.ones((3, 3), dtype=np.float32) / 9.0

    def direct(out_ch, in_ch, scale=1.0):
        c2w[out_ch, in_ch, 1, 1] = scale

    def smooth(out_ch, in_ch, scale=1.0):
        c2w[out_ch, in_ch, :, :] = scale * avg3

    # ---------- conv2: spatially pooled, interpretable feature maps ----------

    # 0/1: smoothed and direct local intensity.
    smooth(0, 0)
    direct(1, 0)

    # 2/3: thresholded brightness and darkness.
    smooth(2, 1)
    smooth(3, 2)

    # 4/5: stronger bright and deep-dark responses.
    smooth(4, 12)
    smooth(5, 13)

    # 6-10: unsigned orientation-specific and center-surround texture.
    for out_ch, a, b in [(6, 3, 4), (7, 5, 6), (8, 7, 8),
                         (9, 9, 10), (10, 14, 15)]:
        smooth(out_ch, a, 0.5)
        smooth(out_ch, b, 0.5)

    # 11: mean unsigned edge response over four orientations.
    for in_ch in range(3, 11):
        direct(11, in_ch, 0.125)

    # 12: broader texture average, including difference-of-Gaussians.
    for in_ch in list(range(3, 11)) + [14, 15]:
        direct(12, in_ch, 0.1)

    # 13/14: brightness with an edge penalty, at two thresholds.
    for out_ch, threshold in [(13, -0.20), (14, -0.35)]:
        direct(out_ch, 0, 1.0)
        for in_ch in range(3, 11):
            direct(out_ch, in_ch, -0.125)
        c2b[out_ch] = threshold

    # 15: dark and textured response.
    direct(15, 2, 1.0)
    for in_ch in range(3, 11):
        direct(15, in_ch, 0.125)
    c2b[15] = -0.05

    # 16/17: local bright and dark blobs relative to eight neighbours.
    c2w[16, 0, 1, 1] = 1.0
    c2w[17, 0, 1, 1] = -1.0
    for r in range(3):
        for c in range(3):
            if r != 1 or c != 1:
                c2w[16, 0, r, c] = -1.0 / 8.0
                c2w[17, 0, r, c] = 1.0 / 8.0

    # 18-21: additional fixed intensity thresholds.
    direct(18, 0, 1.0)
    c2b[18] = -0.40
    direct(19, 0, -1.0)
    c2b[19] = 0.40
    direct(20, 0, 1.0)
    c2b[20] = -0.55
    direct(21, 0, -1.0)
    c2b[21] = 0.55

    # 22/23: less-smoothed sampled intensity and its bright excess.
    smooth(22, 11)
    direct(23, 11)
    c2b[23] = -0.35

    # 24/25: alternative aggregate edge and fine-texture measures.
    for in_ch in range(3, 7):
        direct(24, in_ch, 0.25)
    for in_ch in [9, 10, 14, 15]:
        direct(25, in_ch, 0.25)

    # 26/27: orientation contrast, horizontal-edge minus vertical-edge and reverse.
    for in_ch in [5, 6]:
        direct(26, in_ch, 0.5)
        direct(27, in_ch, -0.5)
    for in_ch in [3, 4]:
        direct(26, in_ch, -0.5)
        direct(27, in_ch, 0.5)

    # 28: bright response with a broader fine-texture penalty.
    direct(28, 0, 1.0)
    direct(28, 14, -0.5)
    direct(28, 15, -0.5)
    c2b[28] = -0.25

    # 29: stronger-threshold bright-smooth response.
    direct(29, 0, 1.0)
    for in_ch in range(3, 11):
        direct(29, in_ch, -0.125)
    c2b[29] = -0.30

    # 30: dark and relatively smooth response.
    direct(30, 0, -1.0)
    for in_ch in range(3, 11):
        direct(30, in_ch, -0.125)
    c2b[30] = 0.30

    # 31: departure of local mean intensity from 0.30 in either direction.
    direct(31, 1, 1.0)
    direct(31, 2, 1.0)

    # ---------- fc: distributed lung-region opacity score ----------

    # Rows run from top to bottom. Columns 0 and 3 are lateral;
    # columns 1 and 2 are closer to the mediastinum.
    lung_weight = np.array(
        [[0.15, 0.35, 0.35, 0.15],
         [0.90, 0.80, 0.80, 0.90],
         [1.00, 0.55, 0.55, 1.00],
         [0.00, 0.00, 0.00, 0.00]], dtype=np.float32
    )

    def add_grid(channel, coefficient):
        for r in range(4):
            for c in range(4):
                fcw[0, channel * 16 + r * 4 + c] = (
                    coefficient * lung_weight[r, c]
                )

    # Increased opacity supports pneumonia.
    add_grid(0, 0.65)
    add_grid(4, 0.15)
    add_grid(13, 0.35)

    # Dark air spaces and strong normal structural texture support NORMAL.
    add_grid(3, -0.90)
    add_grid(5, -0.25)
    add_grid(11, -0.25)
    add_grid(15, -0.20)

    # Hand-set initial operating point.
    fcb[0] = -1.20

    return {
        "conv1.weight": c1w,
        "conv1.bias": c1b,
        "conv2.weight": c2w,
        "conv2.bias": c2b,
        "fc.weight": fcw,
        "fc.bias": fcb,
    }
