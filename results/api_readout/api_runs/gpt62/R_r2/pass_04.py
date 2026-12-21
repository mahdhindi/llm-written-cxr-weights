# readout_v4.py
import numpy as np

def make_readout():
    """Return 256 filter-major weights and one scalar bias."""
    w = np.zeros((16, 4, 4), dtype=np.float64)
    whole = np.full((4, 4), 1.0 / 16.0, dtype=np.float64)

    mid_chest = np.array([
        [0, 0, 0, 0],
        [1, 4, 4, 1],
        [2, 4, 2, 2],
        [0, 0, 0, 0],
    ], dtype=np.float64)
    mid_chest /= mid_chest.sum()
    w[0] = 4.0 * (mid_chest - whole)

    w[1] = -18.0 * whole
    w[2] = -18.0 * whole
    w[3] = -12.0 * whole

    ribs = np.array([
        [0, 0, 0, 0],
        [2, 3, 3, 2],
        [3, 3, 2, 3],
        [0, 0, 0, 0],
    ], dtype=np.float64)
    ribs /= ribs.sum()
    w[10] = -16.0 * ribs
    w[13] = -10.0 * ribs
    w[14] = -22.0 * ribs
    w[15] = -10.0 * ribs

    # Compare orientations at the same wavelength and locations.
    w[8] += 24.0 * ribs
    w[10] -= 24.0 * ribs

    return w.reshape(256), 1.25
