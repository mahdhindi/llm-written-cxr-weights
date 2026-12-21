# readout_v4.py
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    # Lung mask on the 4x4 grid: rows 1-2 only. Rows 0 and 3 hold neck/shoulders/abdomen and the
    # black letterbox bars (a hospital artefact), so they get zero weight. Heart cell (row 2, col 2) reduced.
    lung = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [0.8, 1.0, 1.0, 0.8],
        [0.9, 1.0, 0.7, 0.9],
        [0.0, 0.0, 0.0, 0.0],
    ])

    # column profiles
    flat     = np.array([1.0, 1.0, 1.0, 1.0])   # no column preference
    left     = np.array([1.2, 1.2, 0.8, 0.8])   # "/" ribs: image-left lung (patient's right)
    right    = np.array([0.8, 0.8, 1.2, 1.2])   # "\" ribs: image-right lung
    central  = np.array([0.5, 1.5, 1.5, 0.5])   # vertical lines: mediastinal/heart borders, medial lung
    sobx     = np.array([1.3, 0.6, 1.3, 0.3])   # right chest-wall->lung (col 0), heart->left lung (col 2)
    cen_only = np.array([0.0, 1.0, 1.0, 0.0])   # v4 region test: central columns only
    lat_only = np.array([1.0, 0.0, 0.0, 1.0])   # v4 region test: lateral columns only

    # row selectors
    both  = np.array([0.0, 1.0, 1.0, 0.0])      # both lung rows
    upper = np.array([0.0, 1.0, 0.0, 0.0])      # v4 region test: upper lung row only
    lower = np.array([0.0, 0.0, 1.0, 0.0])      # v4 region test: lower lung row only

    # filter: (reference lung-cell value t, strength a in logits at the reference value, column profile, rows)
    design = {
        0:  (0.500,  0.0, flat,     both),   # brightness: off
        1:  (0.020, -1.0, sobx,     both),   # Sobel x: sharp chest-wall and heart borders -> normal
        2:  (0.030, -2.0, flat,     both),   # Sobel y: crisp lower rib edges -> normal (anchor, whole lung mask)
        3:  (0.008, -0.5, flat,     both),   # Laplacian: fine dark valleys between ribs -> normal
        4:  (0.004, -0.2, central,  both),   # Gabor 2.5 px, vertical lines
        5:  (0.004, -0.2, left,     both),   # Gabor 2.5 px, "/" lines
        6:  (0.006, -0.4, flat,     both),   # Gabor 2.5 px, horizontal lines
        7:  (0.004, -0.2, right,    both),   # Gabor 2.5 px, "\" lines
        8:  (0.008, -0.3, central,  both),   # Gabor 4 px, vertical lines
        9:  (0.008, -0.5, left,     upper),  # Gabor 4 px, "/" lines  -> UPPER lung row only (test)
        10: (0.012, -1.0, cen_only, both),   # Gabor 4 px, horizontal -> CENTRAL columns only (test)
        11: (0.008, -0.5, right,    upper),  # Gabor 4 px, "\" lines  -> UPPER lung row only (test)
        12: (0.010, -0.3, central,  both),   # Gabor 6 px, vertical lines
        13: (0.010, -0.6, left,     lower),  # Gabor 6 px, "/" stripes -> LOWER lung row only (test)
        14: (0.014, -1.2, lat_only, both),   # Gabor 6 px, horizontal -> LATERAL columns only (test)
        15: (0.010, -0.6, right,    lower),  # Gabor 6 px, "\" stripes -> LOWER lung row only (test)
    }

    weights = np.zeros(256, dtype=np.float64)
    for f in range(16):
        t, a, colprof, rowsel = design[f]
        mask = lung * rowsel[:, None] * colprof[None, :]
        mask = mask / mask.sum()               # sums to 1 over the 16 cells
        w = (a / t) * mask
        weights[f * 16:(f + 1) * 16] = w.reshape(16)

    # Bias: constant placing the threshold between the summed edge contributions of the two
    # classes seen in pass 3 (about -11.5 normal, -8.3 pneumonia), slightly on the pneumonia side.
    bias = 10.2
    return weights, float(bias)
