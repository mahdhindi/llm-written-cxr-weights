# readout_final.py
import numpy as np

def make_readout():
    """Return 256 filter-major, row-major weights and one scalar bias."""
    lung = np.array([
        [0.00, 0.00, 0.00, 0.00],
        [0.45, 1.00, 1.00, 0.45],
        [0.65, 1.00, 0.65, 0.65],
        [0.00, 0.00, 0.00, 0.00],
    ], dtype=np.float32)
    lung /= lung.sum()
    whole = np.full((4, 4), 1.0 / 16.0, dtype=np.float32)

    w = np.zeros((16, 4, 4), dtype=np.float32)
    w[0] = 2.0 * (lung - whole)
    w[1] = -12.0 * whole
    w[2] = -16.0 * whole
    w[9] = -4.0 * lung
    w[10] = -8.0 * lung
    w[11] = -4.0 * lung
    w[14] = -8.0 * lung
    return w.reshape(256), 0.8
