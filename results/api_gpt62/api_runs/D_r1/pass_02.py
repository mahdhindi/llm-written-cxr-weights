# weights_examples_practice_v2.py
import numpy as np

def make_weights():
    w = np.zeros((16, 1, 5, 5), dtype=np.float32)
    b = np.zeros(16, dtype=np.float32)
    v = np.zeros((32, 16, 3, 3), dtype=np.float32)
    d = np.zeros(32, dtype=np.float32)
    fc = np.zeros((32, 4, 4), dtype=np.float32)

    tent = np.array([1, 4, 6, 4, 1], dtype=np.float64) / 16
    blur = np.outer(tent, tent)
    w[0, 0] = blur
    w[1, 0] = -blur
    b[1] = 1.0

    y, x = np.mgrid[-2:3, -2:3]
    envelope = np.exp(-(x*x + y*y) / (2 * 1.25**2))

    def signed_pair(first, axis):
        k = axis * envelope
        k = k / np.maximum(k, 0).sum()
        w[first, 0] = k
        w[first + 1, 0] = -k

    signed_pair(2, y + 0.45*x)
    signed_pair(4, y - 0.45*x)
    signed_pair(6, x)

    a = np.array([1, 2, 1], dtype=np.float64) / 4
    avg = np.outer(a, a)

    for j, t in enumerate((0.04, 0.15, 0.23, 0.51)):
        v[j, 1] = -avg
        d[j] = 1.0 - t

    for j, t in ((4, 0.38), (5, 0.78)):
        v[j, 0] = avg
        d[j] = -t

    for i, slope in enumerate((-0.45, -0.45, 0.45, 0.45)):
        line = np.zeros((3, 3), dtype=np.float64)
        for col in range(3):
            dy = slope * (col - 1)
            line[1, col] += a[col] * (1.0 - abs(dy))
            line[1 + int(np.sign(dy)), col] += a[col] * abs(dy)
        for j, t in ((6+i, 0.006), (10+i, 0.166)):
            v[j, 2+i] = line - 0.25*avg
            d[j] = -t

    upright = np.zeros((3, 3), dtype=np.float64)
    upright[:, 1] = a
    for i in range(2):
        for j, t in ((14+i, 0.006), (16+i, 0.166)):
            v[j, 6+i] = upright - 0.25*avg
            d[j] = -t

    strip = np.outer(np.array([-0.5, 1.0, -0.5]), a)
    for i, k in enumerate((strip, -strip, strip.T, -strip.T)):
        for j, t in ((18+i, 0.008), (22+i, 0.208)):
            v[j, 0] = 0.5*k
            v[j, 1] = -0.5*k
            d[j] = -t

    # B = 1/4 local bright estimate + 3/4 local dark estimate.
    # Since ch1 is the complement of the dark estimate, add 0.75
    # to the bias. Subtracting the high-threshold output from the
    # low-threshold output clips B to [0.06, 0.86], up to a constant.
    for j, col, threshold in (
        (26, 2, 0.06), (27, 0, 0.06),
        (28, 2, 0.86), (29, 0, 0.86),
    ):
        v[j, 0, :, col] = 0.25*a
        v[j, 1, :, col] = -0.75*a
        d[j] = 0.75 - threshold

    field = np.array([
        [0,    0,   0,    0],
        [0.50, 1.1, 1.0,  0.50],
        [0.65, 1.1, 0.70, 0.65],
        [0,    0,   0,    0],
    ], dtype=np.float32)
    field /= field.sum()
    ref = np.zeros((4, 4), dtype=np.float32)
    ref[1:3, 1:3] = 0.25

    g_air, g_ref = -11.0, -2.2
    g_rib, g_edge = -23.0, 6.0
    g_bar, g_cross = -11.0, 5.0

    for i, coeff in enumerate((1, -1, -0.11/0.28, 0.11/0.28)):
        fc[i] = g_air * coeff * field
    fc[4] = g_ref * ref
    fc[5] = -fc[4]

    for i in range(4):
        fc[6+i] = 0.5*g_rib*field
        fc[10+i] = -fc[6+i]
    for i in range(2):
        fc[14+i] = g_edge*field
        fc[16+i] = -fc[14+i]
    for i in range(4):
        fc[18+i] = (g_bar if i < 2 else g_cross)*field
        fc[22+i] = -fc[18+i]

    neutral = (g_air*0.054 + g_ref*0.180 + g_rib*0.048
               + g_edge*0.040 + g_bar*0.064 + g_cross*0.036)

    # Four equally weighted comparisons: two lungs x two rows.
    g_contrast = -4.0
    fc[26, 1:3, 1] = g_contrast * 7.0 / 4.0
    fc[26, 1:3, 2] = -g_contrast * 7.0 / 4.0
    fc[27] = -fc[26]
    fc[28] = -fc[26]
    fc[29] = fc[26]
    neutral += g_contrast * 0.25

    return {
        "conv1.weight": w,
        "conv1.bias": b,
        "conv2.weight": v,
        "conv2.bias": d,
        "fc.weight": fc.reshape(1, 512),
        "fc.bias": np.array([-neutral], dtype=np.float32),
    }
