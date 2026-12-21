# readout_v1.py
import numpy as np

def make_readout():
    """Return 256 filter-major weights and one scalar bias."""
    w = np.zeros((16, 4, 4), dtype=np.float64)

    brightness = np.array([
        [0, 0, 0, 0],
        [1, 4, 4, 1],
        [2, 4, 2, 2],
        [0, 0, 0, 0],
    ], dtype=np.float64)
    brightness /= brightness.sum()

    ribs = np.array([
        [0, 0, 0, 0],
        [2, 3, 3, 2],
        [3, 3, 2, 3],
        [0, 0, 0, 0],
    ], dtype=np.float64)
    ribs /= ribs.sum()

    # Each term is gain * (masked mean response - reference level).
    terms = (
        (0,   5.0, brightness, 0.450),
        (2, -18.0, ribs,       0.060),
        (10, -16.0, ribs,      0.012),
        (14, -22.0, ribs,      0.016),
        (13, -10.0, ribs,      0.014),
        (15, -10.0, ribs,      0.014),
    )
    bias = 0.0
    for f, gain, mask, reference in terms:
        w[f] = gain * mask
        bias -= gain * reference

    return w.reshape(256), float(bias)
