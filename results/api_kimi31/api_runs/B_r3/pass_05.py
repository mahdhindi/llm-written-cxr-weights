# weights_zeroshot.py
import numpy as np
import math

def make_weights():
    """Combine local loss of structure with weak central opacity deficit."""

    w1 = np.zeros((16, 5, 5), dtype=np.float32)
    b1 = np.zeros(16, dtype=np.float32)

    yy, xx = np.mgrid[0:5, 0:5]
    rr2 = (yy - 2.0) ** 2 + (xx - 2.0) ** 2

    def gaussian(sigma):
        k = np.exp(-rr2 / (2.0 * sigma * sigma))
        return k / np.sum(k)

    w1[0] = gaussian(1.15)
    w1[1] = np.ones((5, 5), dtype=np.float32) / 25.0

    vertical_profile = np.array([0.0, 1.0, 2.0, 1.0, 0.0])
    horizontal_profile = np.array([1.0, 4.0, 6.0, 4.0, 1.0])
    horizontal_mean = np.outer(vertical_profile, horizontal_profile)
    horizontal_mean /= np.sum(horizontal_mean)
    w1[2] = horizontal_mean
    w1[3] = horizontal_mean.T

    dv = np.zeros((5, 5), dtype=np.float32)
    dv[1:4, 1:4] = np.array(
        [[-1.0, -2.0, -1.0],
         [ 0.0,  0.0,  0.0],
         [ 1.0,  2.0,  1.0]], dtype=np.float32
    ) / 8.0
    dh = dv.T
    w1[4], w1[5] = dv, -dv
    w1[6], w1[7] = dh, -dh

    lap = np.zeros((5, 5), dtype=np.float32)
    lap[1:4, 1:4] = np.array(
        [[0.0,  1.0, 0.0],
         [1.0, -4.0, 1.0],
         [0.0,  1.0, 0.0]], dtype=np.float32
    ) / 4.0
    w1[8], w1[9] = lap, -lap

    second_h = np.zeros((5, 5), dtype=np.float32)
    second_h[1:4, 1:4] = np.array(
        [[1.0, -2.0, 1.0],
         [2.0, -4.0, 2.0],
         [1.0, -2.0, 1.0]], dtype=np.float32
    ) / 8.0
    second_v = second_h.T
    w1[10], w1[11] = second_h, -second_h
    w1[12], w1[13] = second_v, -second_v

    dog = 2.0 * (gaussian(0.75) - gaussian(1.80))
    dog -= np.mean(dog)
    w1[14], w1[15] = dog, -dog

    w2 = np.zeros((32, 16, 3, 3), dtype=np.float32)
    b2 = np.zeros(32, dtype=np.float32)
    avg3 = np.ones((3, 3), dtype=np.float32) / 9.0

    def set_average(channel, source_coefficients, bias):
        b2[channel] = bias
        for source, coefficient in source_coefficients:
            w2[channel, source] = coefficient * avg3

    for channel, threshold in enumerate([0.18, 0.26, 0.34, 0.42, 0.50, 0.60]):
        set_average(channel, [(0, 1.0)], -threshold)

    # Complementary smooth intensity deficits used by the weak added term.
    for offset, threshold in enumerate([0.20, 0.30, 0.40, 0.50, 0.60, 0.70]):
        set_average(6 + offset, [(0, -1.0)], threshold)

    set_average(10, [(1, -1.0)], 0.35)
    set_average(11, [(1, -1.0)], 0.50)
    set_average(12, [(1, 1.0)], -0.45)
    set_average(13, [(1, 1.0)], -0.55)
    set_average(14, [(0, 1.0)], 0.0)
    set_average(15, [(0, -1.0)], 0.12)

    gradient_sources = [(4, 1.0), (5, 1.0), (6, 1.0), (7, 1.0)]
    set_average(16, gradient_sources, -0.005)
    set_average(17, gradient_sources, -0.030)
    set_average(18, [(8, 1.0), (9, 1.0)], -0.005)
    set_average(19, [(8, 1.0), (9, 1.0)], -0.030)
    set_average(20, [(10, 1.0), (11, 1.0)], -0.005)
    set_average(21, [(12, 1.0), (13, 1.0)], -0.005)
    set_average(22, [(14, 1.0)], -0.002)
    set_average(23, [(15, 1.0)], -0.002)
    set_average(24, [(2, 1.0)], -0.32)
    set_average(25, [(3, 1.0)], -0.32)
    set_average(26, [(2, 1.0), (3, -1.0)], 0.0)
    set_average(27, [(2, -1.0), (3, 1.0)], 0.0)

    clear_sources = [(0, -1.0)] + [(s, -2.0) for s in [4, 5, 6, 7]]
    hazy_sources = [(0, 1.0)] + [(s, -2.0) for s in [4, 5, 6, 7]]
    set_average(28, clear_sources, 0.30)
    set_average(29, hazy_sources, -0.24)
    set_average(30, hazy_sources, -0.45)
    set_average(31, [(0, 1.0)], -0.70)

    fc = np.zeros((1, 512), dtype=np.float32)

    local_anatomy = np.array(
        [[0.00, 0.04, 0.04, 0.00],
         [0.02, 0.16, 0.16, 0.02],
         [0.03, 0.20, 0.20, 0.03],
         [0.00, 0.05, 0.05, 0.00]],
        dtype=np.float32
    )
    local_anatomy /= np.sum(local_anatomy)

    central_anatomy = np.array(
        [[0.00, 0.06, 0.06, 0.00],
         [0.00, 0.17, 0.17, 0.00],
         [0.00, 0.22, 0.22, 0.00],
         [0.00, 0.05, 0.05, 0.00]],
        dtype=np.float32
    )
    central_anatomy /= np.sum(central_anatomy)

    # Pass-4 local-structure component, unchanged.
    local_scale = 3.0
    local_coefficients = np.zeros(32, dtype=np.float32)
    local_coefficients[16] = -3.0
    local_coefficients[18] = -2.0
    local_coefficients[20] = -1.0
    local_coefficients[21] = -1.0
    local_coefficients[22] = -8.0
    local_coefficients[23] = 4.0

    # One quarter of pass 3's independent central intensity component.
    intensity_scale = 0.5
    intensity_coefficients = np.zeros(32, dtype=np.float32)
    intensity_coefficients[6:12] = [1.0, 1.0, 1.0, 1.0, 0.8, 0.6]
    intensity_coefficients[10] = 0.50
    intensity_coefficients[11] = 0.30
    intensity_coefficients[14] = -1.0

    for channel in range(32):
        for row in range(4):
            for col in range(4):
                index = channel * 16 + row * 4 + col
                fc[0, index] = (
                    local_scale * local_coefficients[channel]
                    * local_anatomy[row, col]
                    + intensity_scale * intensity_coefficients[channel]
                    * central_anatomy[row, col]
                )

    fc_bias = np.array([0.85], dtype=np.float32)

    return {
        "conv1.weight": w1.reshape(16, 1, 5, 5),
        "conv1.bias": b1,
        "conv2.weight": w2,
        "conv2.bias": b2,
        "fc.weight": fc,
        "fc.bias": fc_bias,
    }
