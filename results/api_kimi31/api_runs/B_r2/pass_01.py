# weights_zeroshot.py
import numpy as np
import math

def make_weights():
    """Hand-designed regional lung-opacification and aeration detector."""

    def gaussian(sigma):
        x = np.arange(5, dtype=np.float64) - 2.0
        v = np.exp(-(x * x) / (2.0 * sigma * sigma))
        g = np.outer(v, v)
        return g / g.sum()

    # ---------------- conv1 ----------------
    c1w = np.zeros((16, 1, 5, 5), dtype=np.float64)
    c1b = np.zeros(16, dtype=np.float64)

    G = gaussian(1.15)
    A = np.ones((5, 5), dtype=np.float64) / 25.0

    # Smoothed image intensity.
    c1w[0, 0] = G
    c1w[1, 0] = A

    # Soft-tissue and dense-tissue excess above fixed display levels.
    c1w[2, 0] = G
    c1b[2] = -0.28
    c1w[3, 0] = G
    c1b[3] = -0.45

    # Amount by which a smoothed region is darker than two aeration levels.
    c1w[4, 0] = -G
    c1b[4] = 0.20
    c1w[5, 0] = -G
    c1b[5] = 0.07

    # Fine-scale bright and dark center-surround responses.
    DoG = 4.0 * (gaussian(0.75) - gaussian(1.60))
    c1w[6, 0] = DoG
    c1w[7, 0] = -DoG

    # Smoothed signed derivatives. Opposite-signed pairs give magnitudes
    # after the first ReLU.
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

    # ---------------- conv2 ----------------
    c2w = np.zeros((32, 16, 3, 3), dtype=np.float64)
    c2b = np.zeros(32, dtype=np.float64)
    avg3 = np.ones((3, 3), dtype=np.float64) / 9.0

    def average_channel(out_channel, in_channel, scale=1.0):
        c2w[out_channel, in_channel] = scale * avg3

    # Regional intensity, thresholded density, and aeration.
    average_channel(0, 0)
    average_channel(1, 1)
    average_channel(2, 2)
    average_channel(3, 3)
    average_channel(4, 4)
    average_channel(5, 5)

    # Unsigned edge energy over four orientations.
    for i in range(8, 16):
        c2w[6, i] = 0.25 * avg3

    # Fine bright/dark structures and their sum.
    average_channel(7, 6)
    average_channel(8, 7)
    average_channel(9, 6)
    c2w[9, 7] += avg3

    # Orientation-specific edge magnitudes.
    c2w[10, 8] = 0.5 * avg3
    c2w[10, 9] = 0.5 * avg3
    c2w[11, 10] = 0.5 * avg3
    c2w[11, 11] = 0.5 * avg3
    for i in range(12, 16):
        c2w[12, i] = 0.25 * avg3

    # Two further density thresholds, now after local spatial pooling.
    average_channel(13, 0)
    c2b[13] = -0.35
    average_channel(14, 0)
    c2b[14] = -0.55

    # Broader bright and dark center-surround measurements.
    center_surround = -np.ones((3, 3), dtype=np.float64) / 8.0
    center_surround[1, 1] = 1.0
    c2w[15, 0] = 4.0 * center_surround
    c2w[16, 0] = -4.0 * center_surround

    # Alternative aeration thresholds.
    average_channel(17, 0, scale=-1.0)
    c2b[17] = 0.28
    average_channel(18, 0, scale=-1.0)
    c2b[18] = 0.12

    # A box-smoothed intensity channel, retained but not used initially.
    average_channel(19, 1)

    # ---------------- anatomical readout ----------------
    fcw = np.zeros((1, 512), dtype=np.float64)

    # Rows run from thoracic inlet/apices toward abdomen. Columns 1 and 2
    # are the central lung fields; the normal heart reduces weight at (2,2).
    lung = np.array([
        [0.00, 0.30, 0.30, 0.00],
        [0.05, 1.00, 1.00, 0.05],
        [0.05, 1.00, 0.85, 0.05],
        [0.00, 0.00, 0.00, 0.00],
    ], dtype=np.float64)
    lung = lung / lung.sum()

    # Positive coefficients indicate evidence of opacification. Darkness
    # has a negative coefficient because persistent aeration favors NORMAL.
    feature_coefficients = {
        0: 26.0,   # regional smoothed intensity
        2: 30.0,   # intensity above 0.28
        3: 8.0,    # intensity above 0.45
        4: -20.0,  # residual darkness below 0.20
        6: 2.0,    # heterogeneous edge/texture energy
        7: 8.0,    # small bright structures
        8: -2.0,   # small dark structures
        13: 10.0,  # intensity above 0.35
        15: 8.0,   # broader local bright contrast
    }

    for channel, coefficient in feature_coefficients.items():
        for r in range(4):
            for c in range(4):
                fcw[0, channel * 16 + r * 4 + c] += coefficient * lung[r, c]

    # Mild exposure compensation using whole-image mean intensity.
    for cell in range(16):
        fcw[0, cell] += -2.0 / 16.0

    fcb = np.array([-6.4], dtype=np.float64)

    return {
        "conv1.weight": c1w,
        "conv1.bias": c1b,
        "conv2.weight": c2w,
        "conv2.bias": c2b,
        "fc.weight": fcw,
        "fc.bias": fcb,
    }
