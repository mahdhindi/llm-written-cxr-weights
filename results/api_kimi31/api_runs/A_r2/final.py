# weights_zeroshot.py
import numpy as np
import math


def make_weights():
    """Return {name: array} with exactly the required shapes."""

    # ---------- Conv1: local brightness, dark-air complements, edges, blobs ----------
    w1 = np.zeros((16, 1, 5, 5), dtype=np.float64)
    b1 = np.zeros(16, dtype=np.float64)

    coords = np.arange(5, dtype=np.float64) - 2.0

    def gaussian2d(sigma):
        q = np.exp(-(coords ** 2) / (2.0 * sigma * sigma))
        q /= q.sum()
        g = np.outer(q, q)
        return g / g.sum()

    g_fine = gaussian2d(1.0)
    g_broad = gaussian2d(1.8)

    w1[0, 0] = g_fine
    w1[1, 0] = g_broad

    # 1 - local intensity. ReLU is inactive only for exactly white input.
    # Max-pooling these maps therefore retains locally dark air.
    w1[2, 0] = -g_fine
    w1[3, 0] = -g_broad
    b1[2] = 1.0
    b1[3] = 1.0

    # Smoothed, antisymmetric five-point derivative.
    smooth = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
    deriv = np.array([1.0, -8.0, 0.0, 8.0, -1.0]) / 12.0
    dx = np.outer(smooth, deriv)
    dx /= np.abs(dx).sum()
    dy = dx.T.copy()

    d_diag_1 = dx + dy
    d_diag_1 /= np.abs(d_diag_1).sum()
    d_diag_2 = dx - dy
    d_diag_2 /= np.abs(d_diag_2).sum()

    w1[4, 0] = dx
    w1[5, 0] = -dx
    w1[6, 0] = dy
    w1[7, 0] = -dy
    w1[8, 0] = d_diag_1
    w1[9, 0] = -d_diag_1
    w1[10, 0] = d_diag_2
    w1[11, 0] = -d_diag_2

    # Positive centre means a bright local centre relative to its neighbours.
    lap = np.zeros((5, 5), dtype=np.float64)
    lap[2, 2] = 1.0
    lap[1, 2] = -0.25
    lap[3, 2] = -0.25
    lap[2, 1] = -0.25
    lap[2, 3] = -0.25
    w1[12, 0] = lap
    w1[13, 0] = -lap

    dog = g_fine - g_broad
    dog /= np.abs(dog).sum()
    w1[14, 0] = dog
    w1[15, 0] = -dog

    # ---------- Conv2: spatial smoothing, thresholds and opponent combinations ----------
    w2 = np.zeros((32, 16, 3, 3), dtype=np.float64)
    b2 = np.zeros(32, dtype=np.float64)

    k3 = np.array(
        [[1.0, 2.0, 1.0],
         [2.0, 4.0, 2.0],
         [1.0, 2.0, 1.0]],
        dtype=np.float64
    ) / 16.0

    def smooth_channel(out_channel, terms, bias=0.0):
        for source_channel, coefficient in terms:
            w2[out_channel, source_channel] += coefficient * k3
        b2[out_channel] = bias

    # 0-3: local brightness envelopes at several scales.
    smooth_channel(0, [(0, 1.0)])
    smooth_channel(1, [(1, 1.0)])
    smooth_channel(2, [(0, 0.5), (1, 0.5)])
    w2[3, 0, 1, 1] = 1.0

    # If C = 1 - local_minimum_intensity, then
    # ReLU(C - (1-t)) = ReLU(t - local_minimum_intensity).
    smooth_channel(4, [(2, 1.0)], bias=-0.80)  # darkness below 0.20
    smooth_channel(5, [(2, 1.0)], bias=-0.70)  # darkness below 0.30
    smooth_channel(6, [(2, 1.0)], bias=-0.60)  # darkness below 0.40
    smooth_channel(7, [(3, 1.0)], bias=-0.70)  # broad darkness below 0.30
    smooth_channel(8, [(3, 1.0)], bias=-0.50)  # broad darkness below 0.50

    # Brightness exceedances.
    smooth_channel(9, [(0, 1.0)], bias=-0.25)
    smooth_channel(10, [(0, 1.0)], bias=-0.35)
    smooth_channel(11, [(0, 1.0)], bias=-0.45)
    smooth_channel(12, [(1, 1.0)], bias=-0.55)
    smooth_channel(13, [(0, 1.0)], bias=-0.65)

    # Absolute directional edge energies from signed ReLU pairs.
    smooth_channel(14, [(4, 1.0), (5, 1.0)])
    smooth_channel(15, [(6, 1.0), (7, 1.0)])
    smooth_channel(16, [(8, 0.5), (9, 0.5), (10, 0.5), (11, 0.5)])
    smooth_channel(
        17,
        [(4, 0.5), (5, 0.5), (6, 0.5), (7, 0.5),
         (8, 0.25), (9, 0.25), (10, 0.25), (11, 0.25)]
    )

    # Laplacian and DoG structure.
    smooth_channel(18, [(12, 1.0), (13, 1.0)])
    smooth_channel(19, [(12, 1.0)])
    smooth_channel(20, [(13, 1.0)])
    smooth_channel(21, [(14, 1.0)])
    smooth_channel(22, [(15, 1.0)])
    smooth_channel(23, [(12, 0.5), (13, 0.5), (14, 0.5), (15, 0.5)])

    # Larger centre-surround contrast on the first pooled brightness map.
    centre_surround = -np.ones((3, 3), dtype=np.float64) / 8.0
    centre_surround[1, 1] = 1.0
    w2[24, 0] = centre_surround
    w2[25, 0] = -centre_surround

    # Approximate local range: local maximum + (1-local minimum) - 1.
    smooth_channel(26, [(0, 1.0), (2, 1.0)], bias=-1.0)
    smooth_channel(27, [(1, 1.0), (3, 1.0)], bias=-1.0)

    # Fine-versus-broad intensity contrast.
    smooth_channel(28, [(0, 1.0), (1, -1.0)])
    smooth_channel(29, [(1, 1.0), (0, -1.0)])

    # Unthresholded dark-air complements.
    smooth_channel(30, [(2, 1.0)])
    smooth_channel(31, [(3, 1.0)])

    # ---------- FC: anatomically weighted opacity score ----------
    fc_w = np.zeros((1, 512), dtype=np.float64)

    # Main lung mask: central upper/lower lungs dominate. Image-right lower
    # weighting is slightly reduced because of the cardiac silhouette.
    lung = np.array(
        [[0.05, 0.35, 0.35, 0.05],
         [0.35, 1.00, 0.90, 0.35],
         [0.25, 1.00, 0.70, 0.25],
         [0.00, 0.15, 0.10, 0.00]],
        dtype=np.float64
    )
    lung /= lung.sum()

    # Perihilar and lower-central mask for consolidation/blob evidence.
    hilar = np.array(
        [[0.00, 0.20, 0.20, 0.00],
         [0.00, 0.80, 1.00, 0.00],
         [0.00, 1.00, 0.70, 0.00],
         [0.00, 0.00, 0.00, 0.00]],
        dtype=np.float64
    )
    hilar /= hilar.sum()

    # Texture mask includes more lateral lung while avoiding most outer corners.
    texture = np.array(
        [[0.00, 0.30, 0.30, 0.00],
         [0.40, 1.00, 0.80, 0.40],
         [0.30, 0.80, 0.50, 0.30],
         [0.00, 0.00, 0.00, 0.00]],
        dtype=np.float64
    )
    texture /= texture.sum()

    # Weak soft-tissue reference for reducing whole-image exposure effects.
    reference = np.array(
        [[0.00, 0.10, 0.10, 0.00],
         [0.00, 0.00, 0.00, 0.00],
         [0.00, 0.00, 0.00, 0.00],
         [0.10, 0.50, 0.50, 0.10]],
        dtype=np.float64
    )
    reference /= reference.sum()

    def add_channel(channel, coefficient, mask):
        start = channel * 16
        fc_w[0, start:start + 16] += coefficient * mask.reshape(16)

    # Dominant signal: bright lung fields, with weak exposure referencing.
    add_channel(0, 3.00, lung)
    add_channel(0, -0.15, reference)
    add_channel(1, 0.50, lung)
    add_channel(2, 0.25, lung)
    add_channel(2, -0.15, reference)

    # Residual dark air argues against pneumonia.
    add_channel(4, -1.00, lung)
    add_channel(5, -6.00, lung)
    add_channel(6, -2.00, lung)
    add_channel(7, -2.00, lung)

    # Supra-threshold opacity, including severe consolidation.
    add_channel(9, 0.25, lung)
    add_channel(10, 2.00, lung)
    add_channel(11, 3.00, lung)
    add_channel(12, 1.50, lung)
    add_channel(13, -0.50, lung)  # limit very bright bone-dominated responses

    # Small texture corrections: diffuse haze often reduces normal air/rib contrast.
    add_channel(14, -0.25, texture)
    add_channel(15, -0.25, texture)
    add_channel(17, -1.00, texture)
    add_channel(23, -0.50, texture)
    add_channel(26, -2.00, texture)
    add_channel(27, -1.00, texture)

    # Bright focal structures support consolidation; dark structures support aeration.
    add_channel(19, 0.75, hilar)
    add_channel(20, -0.50, hilar)
    add_channel(21, 3.00, hilar)
    add_channel(22, -1.00, hilar)
    add_channel(24, 2.00, hilar)
    add_channel(25, -1.00, hilar)
    add_channel(28, 0.50, hilar)
    add_channel(29, -0.25, hilar)

    # A small additional opacity term obtained from the complement maps.
    add_channel(30, -0.25, lung)
    add_channel(31, -0.10, lung)

    fc_b = np.array([-0.35], dtype=np.float64)

    return {
        "conv1.weight": w1.astype(np.float32),
        "conv1.bias": b1.astype(np.float32),
        "conv2.weight": w2.astype(np.float32),
        "conv2.bias": b2.astype(np.float32),
        "fc.weight": fc_w.astype(np.float32),
        "fc.bias": fc_b.astype(np.float32),
    }
