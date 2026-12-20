# weights_zeroshot.py
import numpy as np
import math

def make_weights():
    """Central pulmonary structure loss with calibrated operating point."""

    w1 = np.zeros((16, 5, 5), dtype=np.float32)
    b1 = np.zeros(16, dtype=np.float32)
    yy, xx = np.mgrid[0:5, 0:5]
    rr2 = (yy - 2.0) ** 2 + (xx - 2.0) ** 2

    def gaussian(sigma):
        k = np.exp(-rr2 / (2.0 * sigma * sigma))
        return k / np.sum(k)

    # Local averages.
    w1[0] = gaussian(1.15)
    w1[1] = np.ones((5, 5), dtype=np.float32) / 25.0
    vp = np.array([0.0, 1.0, 2.0, 1.0, 0.0])
    hp = np.array([1.0, 4.0, 6.0, 4.0, 1.0])
    hm = np.outer(vp, hp)
    hm /= np.sum(hm)
    w1[2], w1[3] = hm, hm.T

    # Signed smoothed first derivatives.
    dv = np.zeros((5, 5), dtype=np.float32)
    dv[1:4, 1:4] = np.array(
        [[-1.0, -2.0, -1.0],
         [0.0, 0.0, 0.0],
         [1.0, 2.0, 1.0]], dtype=np.float32
    ) / 8.0
    w1[4], w1[5] = dv, -dv
    w1[6], w1[7] = dv.T, -dv.T

    # Signed isotropic Laplacian.
    lap = np.zeros((5, 5), dtype=np.float32)
    lap[1:4, 1:4] = np.array(
        [[0.0, 1.0, 0.0],
         [1.0, -4.0, 1.0],
         [0.0, 1.0, 0.0]], dtype=np.float32
    ) / 4.0
    w1[8], w1[9] = lap, -lap

    # Signed directional second derivatives.
    second_h = np.zeros((5, 5), dtype=np.float32)
    second_h[1:4, 1:4] = np.array(
        [[1.0, -2.0, 1.0],
         [2.0, -4.0, 2.0],
         [1.0, -2.0, 1.0]], dtype=np.float32
    ) / 8.0
    w1[10], w1[11] = second_h, -second_h
    w1[12], w1[13] = second_h.T, -second_h.T

    # Signed difference-of-Gaussians responses.
    dog = 2.0 * (gaussian(0.75) - gaussian(1.80))
    dog -= np.mean(dog)
    w1[14], w1[15] = dog, -dog

    w2 = np.zeros((32, 16, 3, 3), dtype=np.float32)
    b2 = np.zeros(32, dtype=np.float32)
    avg3 = np.ones((3, 3), dtype=np.float32) / 9.0

    def set_average(channel, sources, bias):
        b2[channel] = bias
        for source, coefficient in sources:
            w2[channel, source] = coefficient * avg3

    # Absolute-brightness features, unused by the final classifier.
    for c, threshold in enumerate([0.18, 0.26, 0.34, 0.42, 0.50, 0.60]):
        set_average(c, [(0, 1.0)], -threshold)

    # Fine and broad intensity-deficit features.
    for offset, threshold in enumerate([0.20, 0.30, 0.40, 0.50, 0.60, 0.70]):
        set_average(6 + offset, [(0, -1.0)], threshold)
    set_average(10, [(1, -1.0)], 0.35)
    set_average(11, [(1, -1.0)], 0.50)
    set_average(12, [(1, 1.0)], -0.45)
    set_average(13, [(1, 1.0)], -0.55)
    set_average(14, [(0, 1.0)], 0.0)
    set_average(15, [(0, -1.0)], 0.12)

    # Fine texture and stronger, unused texture features.
    gradients = [(4, 1.0), (5, 1.0), (6, 1.0), (7, 1.0)]
    set_average(16, gradients, -0.005)
    set_average(17, gradients, -0.030)
    set_average(18, [(8, 1.0), (9, 1.0)], -0.005)
    set_average(19, [(8, 1.0), (9, 1.0)], -0.030)
    set_average(20, [(10, 1.0), (11, 1.0)], -0.005)
    set_average(21, [(12, 1.0), (13, 1.0)], -0.005)

    # Bright-centred and dark-centred local contrast.
    set_average(22, [(14, 1.0)], -0.002)
    set_average(23, [(15, 1.0)], -0.002)

    # Additional unused directional and intensity features.
    set_average(24, [(2, 1.0)], -0.32)
    set_average(25, [(3, 1.0)], -0.32)
    set_average(26, [(2, 1.0), (3, -1.0)], 0.0)
    set_average(27, [(2, -1.0), (3, 1.0)], 0.0)

    clear = [(0, -1.0)] + [(s, -2.0) for s in [4, 5, 6, 7]]
    hazy = [(0, 1.0)] + [(s, -2.0) for s in [4, 5, 6, 7]]
    set_average(28, clear, 0.30)
    set_average(29, hazy, -0.24)
    set_average(30, hazy, -0.45)
    set_average(31, [(0, 1.0)], -0.70)

    fc = np.zeros((1, 512), dtype=np.float32)

    # Central columns only; strongest weights on middle lung zones.
    local_anatomy = np.array(
        [[0.00, 0.04, 0.04, 0.00],
         [0.00, 0.18, 0.18, 0.00],
         [0.00, 0.23, 0.23, 0.00],
         [0.00, 0.05, 0.05, 0.00]], dtype=np.float32
    )
    local_anatomy /= np.sum(local_anatomy)

    central_anatomy = np.array(
        [[0.00, 0.06, 0.06, 0.00],
         [0.00, 0.17, 0.17, 0.00],
         [0.00, 0.22, 0.22, 0.00],
         [0.00, 0.05, 0.05, 0.00]], dtype=np.float32
    )
    central_anatomy /= np.sum(central_anatomy)

    # Preserved normal structure lowers the pneumonia logit.
    local_coefficients = np.zeros(32, dtype=np.float32)
    local_coefficients[16] = -3.0
    local_coefficients[18] = -2.0
    local_coefficients[20] = -1.0
    local_coefficients[21] = -1.0
    local_coefficients[22] = -8.0
    local_coefficients[23] = 4.0

    # Weak complementary central intensity-deficit component.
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
                    3.0 * local_coefficients[channel]
                    * local_anatomy[row, col]
                    + 0.5 * intensity_coefficients[channel]
                    * central_anatomy[row, col]
                )

    return {
        "conv1.weight": w1.reshape(16, 1, 5, 5),
        "conv1.bias": b1,
        "conv2.weight": w2,
        "conv2.bias": b2,
        "fc.weight": fc,
        "fc.bias": np.array([1.30], dtype=np.float32),
    }
