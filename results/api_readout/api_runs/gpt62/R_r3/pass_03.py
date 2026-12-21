# readout_v3.py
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

    reference = np.array([
        [0, 2, 2, 0],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [0, 2, 2, 0],
    ], dtype=np.float32) / 16.0

    whole = np.full((4, 4), 1.0 / 16.0, dtype=np.float32)
    edge_region = 0.5 * whole + 0.5 * lung

    w = np.zeros((16, 4, 4), dtype=np.float32)
    w[0] = 2.0 * (lung - reference)
    w[1] = -12.0 * edge_region
    w[2] = -16.0 * edge_region
    w[9] = -4.0 * edge_region
    w[10] = -8.0 * edge_region
    w[11] = -4.0 * edge_region
    w[14] = -8.0 * edge_region
    return w.reshape(256), 1.0
