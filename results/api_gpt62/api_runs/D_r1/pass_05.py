# weights_examples_practice_v5.py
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
        w[first+1, 0] = -k

    signed_pair(2, y + 0.45*x)
    signed_pair(4, y - 0.45*x)
    signed_pair(6, x)

    for i, t in enumerate((0.72, 0.55, 0.42, 0.25)):
        w[8+i, 0] = -blur
        b[8+i] = t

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

    # Window applied to local minima, then averaged over 9 positions.
    # In the interior ch0 + ch1 - 1 is the local max-minus-min.
    # Conv2 zero padding lacks the implicit -1 at exterior positions;
    # implement that constant using the four window hinges instead
    # only for the window itself; the range correction uses the bias.
    box = np.full((3, 3), 1.0/9.0, dtype=np.float64)
    range_cost = 1.5
    for j, t in ((26, 0.025), (27, 0.125)):
        for i, sign in enumerate((1, -1, -1, 1)):
            v[j, 8+i] = sign*box
        v[j, 0] = -range_cost*box
        v[j, 1] = -range_cost*box
        d[j] = range_cost - t

    field = np.array([
        [0,    0,   0,    0],
        [0.50, 1.1, 1.0,  0.50],
        [0.65, 1.1, 0.70, 0.65],
        [0,    0,   0,    0],
    ], dtype=np.float32)
    field /= field.sum()
    ref = np.zeros((4, 4), dtype=np.float32)
    ref[1:3, 1:3] = 0.25

    patch_field = np.array([
        [0,    0,    0,    0],
        [0.75, 1.0,  0.75, 0.75],
        [1.0,  1.0,  0.35, 1.0],
        [0,    0,    0,    0],
    ], dtype=np.float32)
    patch_field /= patch_field.sum()

    g_air, g_ref = -11.0, -2.2
    g_rib, g_edge = -23.0, 6.0
    g_bar, g_cross = -11.0, 5.0
    g_patch = 10.0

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

    fc[26] = g_patch * patch_field
    fc[27] = -fc[26]

    neutral = (g_air*0.054 + g_ref*0.180 + g_rib*0.048
               + g_edge*0.040 + g_bar*0.064 + g_cross*0.036
               + g_patch*0.030)

    return {
        "conv1.weight": w,
        "conv1.bias": b,
        "conv2.weight": v,
        "conv2.bias": d,
        "fc.weight": fc.reshape(1, 512),
        "fc.bias": np.array([-neutral], dtype=np.float32),
    }
