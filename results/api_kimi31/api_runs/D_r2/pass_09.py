# weights_examples_practice_v9.py
import numpy as np
import math


def make_weights():
    """Original flatness mask plus a modest fine-texture flatness term."""
    w1 = np.zeros((16, 1, 5, 5), dtype=np.float32)
    b1 = np.zeros((16,), dtype=np.float32)
    w2 = np.zeros((32, 16, 3, 3), dtype=np.float32)
    b2 = np.zeros((32,), dtype=np.float32)
    wf = np.zeros((1, 512), dtype=np.float32)
    bf = np.zeros((1,), dtype=np.float32)

    g = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32) / 16.0
    lowpass = np.outer(g, g)
    d = np.array([0.0, -1.0, 0.0, 1.0, 0.0], dtype=np.float32) / 2.0
    kx = np.outer(g, d)
    ky = np.outer(d, g)
    w1[2, 0], w1[3, 0] = kx, -kx
    w1[4, 0], w1[5, 0] = ky, -ky

    dog = 2.0 * (lowpass - np.full((5, 5), 1.0 / 25.0, dtype=np.float32))
    w1[10, 0], w1[11, 0] = dog, -dog

    s = np.outer(
        np.array([1.0, 2.0, 1.0], dtype=np.float32),
        np.array([1.0, 2.0, 1.0], dtype=np.float32)
    ) / 16.0

    # Bounded first-derivative flatness.
    for c in (2, 3, 4, 5):
        w2[24, c] = -0.5 * s
    b2[24] = 0.03

    # Bounded fine-band flatness.
    w2[25, 10] = -s
    w2[25, 11] = -s
    b2[25] = 0.02

    spatial = np.array([
        [0.00, 0.25, 0.25, 0.00],
        [0.60, 1.00, 1.00, 0.60],
        [0.80, 0.60, 0.60, 0.80],
        [0.00, 0.00, 0.00, 0.00],
    ], dtype=np.float32)

    for r in range(4):
        for c in range(4):
            j = r * 4 + c
            wf[0, 24 * 16 + j] = 100.0 * spatial[r, c]
            wf[0, 25 * 16 + j] = 25.0 * spatial[r, c]

    bf[0] = -6.5

    return {
        "conv1.weight": w1,
        "conv1.bias": b1,
        "conv2.weight": w2,
        "conv2.bias": b2,
        "fc.weight": wf,
        "fc.bias": bf,
    }
