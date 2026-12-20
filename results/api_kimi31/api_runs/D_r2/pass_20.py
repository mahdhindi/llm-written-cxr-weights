# weights_examples_practice_final.py
import numpy as np
import math


def make_weights():
    """Hand-written two-scale lung-texture and flatness detector."""
    w1 = np.zeros((16, 1, 5, 5), dtype=np.float32)
    b1 = np.zeros((16,), dtype=np.float32)
    w2 = np.zeros((32, 16, 3, 3), dtype=np.float32)
    b2 = np.zeros((32,), dtype=np.float32)
    wf = np.zeros((1, 512), dtype=np.float32)
    bf = np.zeros((1,), dtype=np.float32)

    # Binomial low-pass envelope used by the derivative filters.
    g = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32) / 16.0
    lowpass = np.outer(g, g)

    # Smoothed horizontal and vertical derivatives and their sign partners.
    d = np.array(
        [0.0, -1.0, 0.0, 1.0, 0.0], dtype=np.float32
    ) / 2.0
    kx = np.outer(g, d)
    ky = np.outer(d, g)
    w1[2, 0], w1[3, 0] = kx, -kx
    w1[4, 0], w1[5, 0] = ky, -ky

    # Diagonal derivative sign pairs.
    diagonal_a = np.zeros((5, 5), dtype=np.float32)
    diagonal_b = np.zeros((5, 5), dtype=np.float32)
    diagonal_a[1, 1], diagonal_a[3, 3] = -0.5, 0.5
    diagonal_b[1, 3], diagonal_b[3, 1] = -0.5, 0.5
    w1[6, 0], w1[7, 0] = diagonal_a, -diagonal_a
    w1[8, 0], w1[9, 0] = diagonal_b, -diagonal_b

    # Fine band-pass measurement and its opposite-sign partner.
    dog = 2.0 * (
        lowpass - np.full((5, 5), 1.0 / 25.0, dtype=np.float32)
    )
    w1[10, 0], w1[11, 0] = dog, -dog

    # Additional 3x3 smoothing before regional pooling.
    s = np.outer(
        np.array([1.0, 2.0, 1.0], dtype=np.float32),
        np.array([1.0, 2.0, 1.0], dtype=np.float32)
    ) / 16.0

    # Channel 5: continuous total directional gradient energy.
    for c in (2, 3, 4, 5):
        w2[5, c] = 0.5 * s
    for c in (6, 7, 8, 9):
        w2[5, c] = 0.25 * s

    # Channel 24: bounded horizontal/vertical gradient flatness.
    for c in (2, 3, 4, 5):
        w2[24, c] = -0.5 * s
    b2[24] = 0.03

    # Channel 25: bounded fine-band flatness.
    w2[25, 10] = -s
    w2[25, 11] = -s
    b2[25] = 0.02

    # Coarse lung-centred anatomical weighting.
    spatial = np.array([
        [0.00, 0.25, 0.25, 0.00],
        [0.60, 1.00, 1.00, 0.60],
        [0.80, 0.60, 0.60, 0.80],
        [0.00, 0.00, 0.00, 0.00],
    ], dtype=np.float32)

    # High flatness and low continuous texture increase the pneumonia logit.
    for r in range(4):
        for c in range(4):
            j = r * 4 + c
            wf[0, 5 * 16 + j] = -2.0 * spatial[r, c]
            wf[0, 24 * 16 + j] = 100.0 * spatial[r, c]
            wf[0, 25 * 16 + j] = 25.0 * spatial[r, c]

    bf[0] = -5.7

    return {
        "conv1.weight": w1,
        "conv1.bias": b1,
        "conv2.weight": w2,
        "conv2.bias": b2,
        "fc.weight": wf,
        "fc.bias": bf,
    }
