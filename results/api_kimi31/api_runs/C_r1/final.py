# weights_examples.py
import numpy as np
import math


def make_weights():
    """Return deterministic, hand-designed weights for WrittenCNN."""
    w1 = np.zeros((16, 1, 5, 5), dtype=np.float32)
    b1 = np.zeros((16,), dtype=np.float32)
    w2 = np.zeros((32, 16, 3, 3), dtype=np.float32)
    b2 = np.zeros((32,), dtype=np.float32)
    wf = np.zeros((1, 512), dtype=np.float32)

    # Normalised binomial Gaussian and a broader, flat local average.
    q = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32)
    gaussian = np.outer(q, q) / 256.0
    box = np.ones((5, 5), dtype=np.float32) / 25.0

    w1[0, 0] = gaussian
    w1[1, 0] = box

    # Thresholded darkness and brightness.
    w1[2, 0] = -gaussian
    b1[2] = 0.30
    w1[3, 0] = -gaussian
    b1[3] = 0.48
    w1[4, 0] = gaussian
    b1[4] = -0.42
    w1[5, 0] = gaussian
    b1[5] = -0.62

    # Smoothed derivatives. Positive and negative parts sum to 1 and -1.
    d = np.array([-1.0, -2.0, 0.0, 2.0, 1.0], dtype=np.float32)
    gx = np.outer(q, d) / 48.0
    gy = gx.T
    w1[6, 0] = gx
    w1[7, 0] = -gx
    w1[8, 0] = gy
    w1[9, 0] = -gy

    # Zero-DC centre-surround filters.
    delta = np.zeros((5, 5), dtype=np.float32)
    delta[2, 2] = 1.0
    w1[10, 0] = delta - gaussian
    w1[11, 0] = gaussian - delta

    # Bright-line detectors, embedded in the centre of each 5 x 5 kernel.
    def embed3(a):
        z = np.zeros((5, 5), dtype=np.float32)
        z[1:4, 1:4] = np.asarray(a, dtype=np.float32)
        return z

    horizontal = np.array(
        [[-1, -1, -1],
         [ 2,  2,  2],
         [-1, -1, -1]], dtype=np.float32
    ) / 6.0
    diagonal = np.array(
        [[ 2, -1, -1],
         [-1,  2, -1],
         [-1, -1,  2]], dtype=np.float32
    ) / 6.0

    w1[12, 0] = embed3(horizontal)
    w1[13, 0] = embed3(horizontal.T)
    w1[14, 0] = embed3(diagonal)
    w1[15, 0] = embed3(np.fliplr(diagonal))

    # Three-by-three binomial smoothing for second-layer combinations.
    s = np.array([1.0, 2.0, 1.0], dtype=np.float32)
    smooth = np.outer(s, s) / 16.0

    def smoothed_channel(out_channel, sources):
        for in_channel, multiplier in sources:
            w2[out_channel, in_channel] += multiplier * smooth

    def centre_channel(out_channel, sources):
        for in_channel, multiplier in sources:
            w2[out_channel, in_channel, 1, 1] += multiplier

    # Intensity and thresholded aeration/opacity.
    smoothed_channel(0, [(0, 1.0)])
    smoothed_channel(1, [(1, 1.0)])
    smoothed_channel(2, [(2, 1.0)])
    smoothed_channel(3, [(3, 1.0)])
    smoothed_channel(4, [(4, 1.0)])
    smoothed_channel(5, [(5, 1.0)])
    smoothed_channel(6, [(0, 1.0)])
    b2[6] = -0.32
    smoothed_channel(7, [(0, -1.0)])
    b2[7] = 0.32

    # Opposite derivative polarities approximate absolute edge responses.
    smoothed_channel(8, [(6, 0.5), (7, 0.5)])
    smoothed_channel(9, [(8, 0.5), (9, 0.5)])
    smoothed_channel(10, [(6, 0.25), (7, 0.25),
                          (8, 0.25), (9, 0.25)])
    smoothed_channel(11, [(6, 0.375), (7, 0.375),
                          (8, 0.125), (9, 0.125)])
    smoothed_channel(12, [(6, 0.125), (7, 0.125),
                          (8, 0.375), (9, 0.375)])

    # Fine centre-surround contrast.
    smoothed_channel(13, [(10, 0.5), (11, 0.5)])
    smoothed_channel(14, [(10, 1.0)])
    smoothed_channel(15, [(11, 1.0)])

    # Oriented and total bright-line responses.
    smoothed_channel(16, [(12, 1.0)])
    smoothed_channel(17, [(13, 1.0)])
    smoothed_channel(18, [(14, 0.5), (15, 0.5)])
    smoothed_channel(19, [(12, 0.25), (13, 0.25),
                          (14, 0.25), (15, 0.25)])

    # General fine structure, perihilar patchiness and rib-like responses.
    smoothed_channel(20, [(6, 0.125), (7, 0.125),
                          (8, 0.125), (9, 0.125),
                          (10, 0.25), (11, 0.25)])
    smoothed_channel(21, [(10, 0.25), (11, 0.25),
                          (12, 0.125), (13, 0.125),
                          (14, 0.125), (15, 0.125)])
    smoothed_channel(22, [(12, 0.5), (13, 0.5)])
    smoothed_channel(23, [(14, 0.5), (15, 0.5)])

    # Less-smoothed alternatives, preserving somewhat more local detail.
    centre_channel(24, [(0, 1.0)])
    centre_channel(25, [(0, -1.0)])
    b2[25] = 0.40
    centre_channel(26, [(4, 1.0)])
    centre_channel(27, [(2, 1.0)])
    smoothed_channel(28, [(6, 0.125), (7, 0.125),
                          (8, 0.125), (9, 0.125),
                          (12, 0.125), (13, 0.125),
                          (14, 0.125), (15, 0.125)])

    # Spatial masks. Row zero is the top and column zero is image-left.
    lung = np.array(
        [[0.15, 0.35, 0.35, 0.15],
         [0.75, 1.00, 1.00, 0.75],
         [0.90, 0.75, 0.75, 0.90],
         [0.05, 0.05, 0.05, 0.05]], dtype=np.float32
    )

    # More lateral weighting for dark, aerated and ribbed lung.
    aerated = np.array(
        [[0.10, 0.30, 0.30, 0.10],
         [1.00, 0.65, 0.65, 1.00],
         [1.00, 0.55, 0.55, 1.00],
         [0.00, 0.00, 0.00, 0.00]], dtype=np.float32
    )

    # Perihilar/central weighting for hazy and patchy opacity.
    central = np.array(
        [[0.00, 0.20, 0.20, 0.00],
         [0.25, 1.00, 1.00, 0.25],
         [0.35, 0.80, 0.80, 0.35],
         [0.00, 0.00, 0.00, 0.00]], dtype=np.float32
    )

    def add_masked(channel, mask, coefficient):
        weights = coefficient * mask / np.sum(mask)
        wf[0, channel * 16:(channel + 1) * 16] = weights.reshape(-1)

    # Absolute opacity in the lung region.
    add_masked(0, lung, 3.00)
    add_masked(6, lung, 1.00)
    add_masked(24, lung, 0.75)

    # Darkness is evidence for aerated, normal lung.
    add_masked(2, aerated, -2.00)
    add_masked(3, aerated, -4.00)
    add_masked(7, aerated, -1.00)
    add_masked(25, aerated, -0.75)
    add_masked(27, aerated, -0.50)

    # Soft perihilar opacity; dense brightness is downweighted because bones,
    # mediastinum and abdomen are also dense.
    add_masked(4, central, 1.50)
    add_masked(5, central, 0.25)
    add_masked(26, central, 0.25)

    # Crisp normal rib/vascular structure is modest evidence against pneumonia.
    add_masked(8, aerated, -0.40)
    add_masked(9, aerated, -0.40)
    add_masked(10, aerated, -1.50)
    add_masked(13, aerated, -0.40)
    add_masked(19, aerated, -0.60)
    add_masked(20, aerated, -0.30)

    # A small positive term allows streaky/patchy perihilar pneumonia.
    add_masked(21, central, 0.40)

    # Exposure-resistant lateral-lung versus central-mediastinal contrast.
    # The weights sum to zero: normally the centre is much brighter than the
    # lateral lungs; opacification makes this difference less negative.
    contrast = np.array(
        [[0.0,  0.0,  0.0, 0.0],
         [1.0, -1.0, -1.0, 1.0],
         [1.0, -1.0, -1.0, 1.0],
         [0.0,  0.0,  0.0, 0.0]], dtype=np.float32
    )
    wf[0, 1 * 16:2 * 16] = (2.00 * contrast / 4.0).reshape(-1)

    fc_bias = np.array([-0.60], dtype=np.float32)

    return {
        "conv1.weight": w1,
        "conv1.bias": b1,
        "conv2.weight": w2,
        "conv2.bias": b2,
        "fc.weight": wf,
        "fc.bias": fc_bias,
    }
