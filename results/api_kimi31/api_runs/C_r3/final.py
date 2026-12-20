# weights_examples.py
import numpy as np
import math


def make_weights():
    """Return deterministic, hand-designed weights with the required shapes."""
    conv1_w = np.zeros((16, 1, 5, 5), dtype=np.float32)
    conv1_b = np.zeros((16,), dtype=np.float32)
    conv2_w = np.zeros((32, 16, 3, 3), dtype=np.float32)
    conv2_b = np.zeros((32,), dtype=np.float32)
    fc_w = np.zeros((1, 512), dtype=np.float32)
    fc_b = np.array([0.20], dtype=np.float32)

    # Coordinate system for the 5 x 5 first-layer filters.
    coords = np.arange(-2, 3, dtype=np.float64)
    X, Y = np.meshgrid(coords, coords)

    def gaussian(sigma):
        g = np.exp(-(X * X + Y * Y) / (2.0 * sigma * sigma))
        return g / np.sum(g)

    def unit_l1(k):
        return k / np.sum(np.abs(k))

    G = gaussian(1.10)
    Gfine = gaussian(0.65)
    Gbroad = gaussian(1.80)
    box = np.ones((5, 5), dtype=np.float64) / 25.0

    # Broad smoothing along one direction, narrower along the other.
    grow = np.exp(-(coords * coords) / (2.0 * 1.80 * 1.80))
    grow /= np.sum(grow)
    gcol = np.exp(-(coords * coords) / (2.0 * 1.00 * 1.00))
    gcol /= np.sum(gcol)
    Gh = np.outer(gcol, grow)
    Gv = np.outer(grow, gcol)

    sigma = 1.10
    dx = unit_l1(-(X / (sigma * sigma)) * G)
    dy = unit_l1(-(Y / (sigma * sigma)) * G)
    dxx = unit_l1(((X * X - sigma * sigma) / (sigma ** 4)) * G)
    dyy = unit_l1(((Y * Y - sigma * sigma) / (sigma ** 4)) * G)
    dxy = unit_l1((X * Y / (sigma ** 4)) * G)

    delta = np.zeros((5, 5), dtype=np.float64)
    delta[2, 2] = 1.0

    laplacian = np.zeros((5, 5), dtype=np.float64)
    laplacian[1, 2] = 1.0
    laplacian[3, 2] = 1.0
    laplacian[2, 1] = 1.0
    laplacian[2, 3] = 1.0
    laplacian[2, 2] = -4.0

    kernels = [
        G,                  # 0: general low-pass image
        box,                # 1: independent flat low-pass measurement
        Gfine,              # 2: fine smoothed image
        Gh,                 # 3: horizontally broader smoothing
        Gv,                 # 4: vertically broader smoothing
        dx,                 # 5: horizontal intensity derivative
        dy,                 # 6: vertical intensity derivative
        delta - G,          # 7: local unsharp residual
        laplacian,          # 8: fine bright/dark structure
        Gfine - Gbroad,     # 9: centre-surround blob measurement
        dxx,                # 10: horizontal curvature
        dyy,                # 11: vertical curvature
        dxy,                # 12: diagonal curvature
        Gh - Gv,            # 13: smoothing anisotropy
        delta - box,        # 14: sharp local residual
        Gbroad,             # 15: broad regional opacity
    ]

    for i, kernel in enumerate(kernels):
        conv1_w[i, 0] = kernel.astype(np.float32)

    avg3 = np.ones((3, 3), dtype=np.float32) / 9.0

    def smooth_channel(out_channel, in_channel, gain=1.0, bias=0.0):
        conv2_w[out_channel, in_channel] += np.float32(gain) * avg3
        conv2_b[out_channel] += np.float32(bias)

    def threshold_pair(bright_channel, dark_channel, in_channel, threshold):
        smooth_channel(bright_channel, in_channel, 1.0, -threshold)
        smooth_channel(dark_channel, in_channel, -1.0, threshold)

    # Complementary soft opacity measurements at several densities/scales.
    threshold_pair(0, 1, 0, 0.30)
    threshold_pair(2, 3, 0, 0.42)
    threshold_pair(4, 5, 1, 0.30)
    threshold_pair(6, 7, 1, 0.42)
    threshold_pair(8, 9, 15, 0.24)

    # Unthresholded regional intensity for exposure-relative spatial weighting.
    smooth_channel(10, 0)
    smooth_channel(11, 1)

    # Signed detail and edge measurements.
    smooth_channel(12, 7, 2.0, -0.005)
    smooth_channel(13, 7, -2.0, -0.005)
    smooth_channel(14, 5, 4.0)
    smooth_channel(15, 5, -4.0)
    smooth_channel(16, 6, 4.0)
    smooth_channel(17, 6, -4.0)
    smooth_channel(18, 9, 3.0, -0.005)
    smooth_channel(19, 9, -3.0, -0.005)
    smooth_channel(20, 8, 0.5)
    smooth_channel(21, 8, -0.5)

    # Oriented structure and residuals.
    smooth_channel(22, 3, 1.0)
    smooth_channel(22, 4, -1.0)
    smooth_channel(23, 4, 1.0)
    smooth_channel(23, 3, -1.0)
    smooth_channel(24, 14, 2.0)
    smooth_channel(25, 14, -2.0)

    # Isotropic curvature from both second derivatives.
    smooth_channel(26, 10, 1.0)
    smooth_channel(26, 11, 1.0)
    smooth_channel(27, 10, -1.0)
    smooth_channel(27, 11, -1.0)

    threshold_pair(28, 29, 2, 0.30)
    smooth_channel(30, 12, 3.0)
    smooth_channel(31, 12, -3.0)

    # Normalised anatomical weighting: both lungs, strongest in the two
    # central grid rows, with weaker apical, basal and lateral contributions.
    lung_grid = np.array([
        [0.00, 0.25, 0.25, 0.00],
        [0.05, 0.80, 0.80, 0.05],
        [0.05, 1.00, 1.00, 0.05],
        [0.00, 0.25, 0.25, 0.00],
    ], dtype=np.float32)
    lung_grid /= np.sum(lung_grid)

    def set_grid(channel, coefficient, grid):
        start = channel * 16
        fc_w[0, start:start + 16] = (
            np.float32(coefficient) * grid
        ).reshape(16)

    def score_opacity_pair(bright, dark, coefficient):
        set_grid(bright, coefficient, lung_grid)
        set_grid(dark, -coefficient, lung_grid)

    # Main score: bright regional response minus dark air-filled response.
    score_opacity_pair(0, 1, 2.50)
    score_opacity_pair(2, 3, 1.25)
    score_opacity_pair(4, 5, 1.25)
    score_opacity_pair(6, 7, 0.75)
    score_opacity_pair(8, 9, 1.50)
    score_opacity_pair(28, 29, 0.75)

    # Compare lung intensity against mean whole-frame intensity. This grid
    # sums to zero, so adding a constant to every pixel has little effect.
    relative_grid = lung_grid - np.full((4, 4), 1.0 / 16.0, dtype=np.float32)
    set_grid(10, 1.00, relative_grid)
    set_grid(11, 0.50, relative_grid)

    # Small rib/edge penalty; deliberately much weaker than regional opacity.
    for channel in (14, 15, 16, 17):
        set_grid(channel, -0.04, lung_grid)

    # Very weak centre-surround evidence for patchy airspace opacities.
    set_grid(18, 0.03, lung_grid)
    set_grid(19, 0.03, lung_grid)

    return {
        "conv1.weight": conv1_w,
        "conv1.bias": conv1_b,
        "conv2.weight": conv2_w,
        "conv2.bias": conv2_b,
        "fc.weight": fc_w,
        "fc.bias": fc_b,
    }
