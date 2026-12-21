# readout_v3.py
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

    flat    = np.array([1.0, 1.0, 1.0, 1.0])   # no column preference
    left    = np.array([1.2, 1.2, 0.8, 0.8])   # "/" ribs: image-left lung (patient's right)
    right   = np.array([0.8, 0.8, 1.2, 1.2])   # "\" ribs: image-right lung
    central = np.array([0.5, 1.5, 1.5, 0.5])   # v3: vertical lines -> mediastinal/heart borders, medial lung
    sobx    = np.array([1.3, 0.6, 1.3, 0.3])   # v3: right chest-wall->lung (col 0), heart->left lung (col 2);
                                               #     col 3 cut (only skin/arm->background fires there)

    # filter: (reference lung-cell value t, strength a in logits at the reference value, column profile)
    design = {
        0:  (0.500,  0.0, flat),     # brightness: off (lung-cell brightness did not differ between classes)
        1:  (0.020, -1.0, sobx),     # Sobel x: sharp chest-wall and heart borders -> normal
        2:  (0.030, -2.0, flat),     # Sobel y: crisp lower rib edges -> normal
        3:  (0.008, -0.5, flat),     # Laplacian: fine dark valleys between ribs -> normal
        4:  (0.004, -0.2, central),  # Gabor 2.5 px, vertical lines
        5:  (0.004, -0.2, left),     # Gabor 2.5 px, "/" lines
        6:  (0.006, -0.4, flat),     # Gabor 2.5 px, horizontal lines
        7:  (0.004, -0.2, right),    # Gabor 2.5 px, "\" lines
        8:  (0.008, -0.3, central),  # Gabor 4 px, vertical lines
        9:  (0.008, -0.5, left),     # Gabor 4 px, "/" lines (sloping ribs, image-left lung)
        10: (0.012, -1.0, flat),     # Gabor 4 px, horizontal lines (ribs)
        11: (0.008, -0.5, right),    # Gabor 4 px, "\" lines (sloping ribs, image-right lung)
        12: (0.010, -0.3, central),  # Gabor 6 px, vertical lines
        13: (0.010, -0.6, left),     # Gabor 6 px, "/" rib stripes
        14: (0.014, -1.2, flat),     # Gabor 6 px, horizontal rib stripes
        15: (0.010, -0.6, right),    # Gabor 6 px, "\" rib stripes
    }

    weights = np.zeros(256, dtype=np.float64)
    for f in range(16):
        t, a, colprof = design[f]
        mask = lung * colprof[None, :]
        mask = mask / mask.sum()               # sums to 1 over the 16 cells
        w = (a / t) * mask
        weights[f * 16:(f + 1) * 16] = w.reshape(16)

    # Bias: constant placing the threshold between the edge-energy level of crisp (normal)
    # and hazy (pneumonia) lungs; raised slightly from v2 (see explanation).
    bias = 10.7
    return weights, float(bias)
