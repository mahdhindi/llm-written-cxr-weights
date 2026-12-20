# weights_examples_practice_v6.py
import numpy as np
import math


def make_weights():
    """Total lung gradients with a small exposure-related brightness term."""
    w1 = np.zeros((16, 1, 5, 5), dtype=np.float32)
    b1 = np.zeros((16,), dtype=np.float32)
    w2 = np.zeros((32, 16, 3, 3), dtype=np.float32)
    b2 = np.zeros((32,), dtype=np.float32)
    wf = np.zeros((1, 512), dtype=np.float32)
    bf = np.zeros((1,), dtype=np.float32)

    g = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32) / 16.0
    w1[0, 0] = np.outer(g, g)

    d = np.array([0.0, -1.0, 0.0, 1.0, 0.0], dtype=np.float32) / 2.0
    kx = np.outer(g, d)
    ky = np.outer(d, g)
    w1[2, 0], w1[3, 0] = kx, -kx
    w1[4, 0], w1[5, 0] = ky, -ky

    diagonal_a = np.zeros((5, 5), dtype=np.float32)
    diagonal_b = np.zeros((5, 5), dtype=np.float32)
    diagonal_a[1, 1], diagonal_a[3, 3] = -0.5, 0.5
    diagonal_b[1, 3], diagonal_b[3, 1] = -0.5, 0.5
    w1[6, 0], w1[7, 0] = diagonal_a, -diagonal_a
    w1[8, 0], w1[9, 0] = diagonal_b, -diagonal_b

    s = np.outer(
        np.array([1.0, 2.0, 1.0], dtype=np.float32),
        np.array([1.0, 2.0, 1.0], dtype=np.float32)
    ) / 16.0

    # Channel 0: smoothed regional brightness.
    w2[0, 0] = s

    # Channel 5: ReLU pairs approximate absolute directional derivatives.
    for c in (2, 3, 4, 5):
        w2[5, c] = 0.5 * s
    for c in (6, 7, 8, 9):
        w2[5, c] = 0.25 * s

    spatial = np.array([
        [0.00, 0.25, 0.25, 0.00],
        [0.60, 1.00, 1.00, 0.60],
        [0.80, 0.60, 0.60, 0.80],
        [0.00, 0.00, 0.00, 0.00],
    ], dtype=np.float32)

    for r in range(4):
        for c in range(4):
            j = r * 4 + c
            wf[0, 5 * 16 + j] = -10.0 * spatial[r, c]
            wf[0, 0 * 16 + j] = -0.5 * spatial[r, c]

    bf[0] = 4.0

    return {
        "conv1.weight": w1,
        "conv1.bias": b1,
        "conv2.weight": w2,
        "conv2.bias": b2,
        "fc.weight": wf,
        "fc.bias": bf,
    }
