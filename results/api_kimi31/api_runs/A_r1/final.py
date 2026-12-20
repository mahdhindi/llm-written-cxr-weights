# weights_zeroshot.py
import numpy as np
import math


def make_weights():
    """Return deterministic, hand-designed weights for WrittenCNN."""
    # ------------------------------------------------------------------
    # conv1: smoothed intensity, soft intensity thresholds, and texture.
    # ------------------------------------------------------------------
    w1 = np.zeros((16, 1, 5, 5), dtype=np.float64)
    b1 = np.zeros(16, dtype=np.float64)

    axis = np.arange(5, dtype=np.float64) - 2.0
    xx = axis[None, :]
    yy = axis[:, None]

    def gaussian(sigma):
        k = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
        return k / np.sum(k)

    sigma = 1.15
    G = gaussian(sigma)

    # Local brightness and brightness above successively higher levels.
    b1[0] = 0.0
    w1[0, 0] = G
    for channel, threshold in enumerate(
        (0.18, 0.32, 0.46, 0.60), start=1
    ):
        w1[channel, 0] = G
        b1[channel] = -threshold

    # Local darkness below successively higher levels.
    for channel, threshold in enumerate(
        (0.18, 0.32, 0.46), start=5
    ):
        w1[channel, 0] = -G
        b1[channel] = threshold

    # Signed band-pass responses. Their later sum approximates magnitude.
    bandpass = 2.0 * (gaussian(0.75) - gaussian(1.80))
    w1[8, 0] = bandpass
    w1[9, 0] = -bandpass

    # Signed smoothed derivatives.
    dx = (xx / (sigma * sigma)) * G
    dy = (yy / (sigma * sigma)) * G
    w1[10, 0] = dx
    w1[11, 0] = -dx
    w1[12, 0] = dy
    w1[13, 0] = -dy

    # Signed horizontal second derivative.
    dxx = 0.5 * ((xx * xx - sigma * sigma) / (sigma ** 4)) * G
    w1[14, 0] = dxx
    w1[15, 0] = -dxx

    # ------------------------------------------------------------------
    # conv2: regional feature construction.
    # ------------------------------------------------------------------
    w2 = np.zeros((32, 16, 3, 3), dtype=np.float64)
    b2 = np.zeros(32, dtype=np.float64)

    smooth = np.array(
        [[1.0, 2.0, 1.0],
         [2.0, 4.0, 2.0],
         [1.0, 2.0, 1.0]],
        dtype=np.float64,
    ) / 16.0

    def put(output, terms, bias=0.0, kernel=None):
        if kernel is None:
            kernel = smooth
        for source, scale in terms:
            w2[output, source] += scale * kernel
        b2[output] = bias

    # Regional soft intensity histogram.
    for channel in range(8):
        put(channel, [(channel, 1.0)])

    # Band-pass magnitude and its thresholded version.
    put(8, [(8, 1.0), (9, 1.0)])
    put(9, [(8, 1.0), (9, 1.0)], bias=-0.025)

    # Horizontal, vertical, and combined gradient magnitudes.
    put(10, [(10, 1.0), (11, 1.0)])
    put(11, [(12, 1.0), (13, 1.0)])
    put(12, [(10, 0.5), (11, 0.5), (12, 0.5), (13, 0.5)])

    # Second-derivative magnitude and aggregate texture.
    put(13, [(14, 1.0), (15, 1.0)])
    put(14, [
        (8, 1.0), (9, 1.0),
        (10, 0.25), (11, 0.25), (12, 0.25), (13, 0.25),
    ])

    # Smooth bright regions: brightness minus local band-pass contrast.
    for channel, threshold in zip(
        (15, 16, 17, 18), (0.24, 0.34, 0.44, 0.54)
    ):
        put(channel, [(0, 1.0), (8, -1.0), (9, -1.0)],
            bias=-threshold)

    # Bright regions in which patchy/reticular texture is allowed.
    put(19, [(0, 1.0), (8, 2.0), (9, 2.0)], bias=-0.40)
    put(20, [(0, 1.0), (8, 2.0), (9, 2.0)], bias=-0.52)

    # Smooth dark regions.
    for channel, threshold in zip((21, 22, 23), (0.24, 0.34, 0.44)):
        put(channel, [(0, -1.0), (8, -1.0), (9, -1.0)],
            bias=threshold)

    # Medium-scale centre-surround bright and dark blobs.
    centre_surround = np.full((3, 3), -1.0 / 8.0, dtype=np.float64)
    centre_surround[1, 1] = 1.0
    put(24, [(0, 1.0)], kernel=centre_surround)
    put(25, [(0, 1.0)], bias=-0.03, kernel=centre_surround)
    put(26, [(0, -1.0)], kernel=centre_surround)
    put(27, [(0, -1.0)], bias=-0.03, kernel=centre_surround)

    # Gradient-suppressed bright/dark regions.
    gradient_terms = [(10, -0.25), (11, -0.25),
                      (12, -0.25), (13, -0.25)]
    put(28, [(0, 1.0)] + gradient_terms, bias=-0.34)
    put(29, [(0, -1.0)] + gradient_terms, bias=0.34)

    # Strong mixed texture, and an auxiliary brightness threshold.
    put(30, [
        (8, 1.0), (9, 1.0),
        (10, 0.25), (11, 0.25), (12, 0.25), (13, 0.25),
    ], bias=-0.08)
    put(31, [(0, 1.0)], bias=-0.28)

    # ------------------------------------------------------------------
    # fc: lung-centred regional opacity score.
    # ------------------------------------------------------------------
    lung = np.array(
        [[0.00, 0.30, 0.30, 0.00],
         [0.45, 1.00, 0.90, 0.45],
         [0.55, 0.85, 0.75, 0.55],
         [0.00, 0.30, 0.25, 0.00]],
        dtype=np.float64,
    )
    lung /= np.sum(lung)

    # Central upper/lower soft tissue provides a modest exposure reference.
    reference = np.zeros((4, 4), dtype=np.float64)
    reference[0, 1:3] = 1.0
    reference[3, 1:3] = 1.0
    reference /= np.sum(reference)

    fc_w = np.zeros(512, dtype=np.float64)

    def add_feature(channel, coefficient, region=lung):
        start = channel * 16
        fc_w[start:start + 16] += coefficient * region.reshape(16)

    # Mean lung brightness, partially referenced to central body brightness.
    add_feature(0, 5.0, lung)
    add_feature(0, -1.5, reference)

    # (channel, coefficient, nominal NORMAL lung-region activation)
    contributions = [
        (2,  4.00, 0.100),   # brightness above 0.32
        (3,  3.00, 0.025),   # brightness above 0.46
        (6, -3.00, 0.025),   # darkness below 0.32
        (16, 5.00, 0.012),   # smooth opacity above 0.34
        (17, 4.00, 0.003),   # smooth opacity above 0.44
        (19, 2.00, 0.040),   # bright, possibly patchy opacity
        (20, 1.00, 0.003),   # stronger textured opacity
        (22, -2.00, 0.030),  # smooth dark lung
        (25, 0.75, 0.015),   # localized bright blob
        (27, -0.50, 0.015),  # localized dark blob
        (28, 1.00, 0.012),   # gradient-suppressed opacity
        (30, 0.40, 0.030),   # small independent texture contribution
    ]

    for channel, coefficient, _ in contributions:
        add_feature(channel, coefficient)

    # Calibrate against an explicit nominal NORMAL example rather than
    # claiming probabilistic calibration from nonexistent training data.
    nominal_score = 5.0 * 0.36 - 1.5 * 0.52
    nominal_score += sum(
        coefficient * nominal
        for _, coefficient, nominal in contributions
    )
    fc_b = np.array([-0.70 - nominal_score], dtype=np.float64)

    return {
        "conv1.weight": w1.astype(np.float32),
        "conv1.bias": b1.astype(np.float32),
        "conv2.weight": w2.astype(np.float32),
        "conv2.bias": b2.astype(np.float32),
        "fc.weight": fc_w.reshape(1, 512).astype(np.float32),
        "fc.bias": fc_b.astype(np.float32),
    }
