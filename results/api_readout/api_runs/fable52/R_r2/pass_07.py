# readout_v5b.py  (version 5 weights, bias 10.5; baseline on the first practice set)
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    # Lung mask on the 4x4 grid. Rows 0 and 3 (neck/shoulders/abdomen and the black letterbox bars,
    # a hospital artefact) get zero weight. Concentrated on the central columns (always chest;
    # perihilar and medial lung) with the lower lung row somewhat heavier; lateral columns
    # (arms, skin edges, markers, framing) keep only a small weight.
    lung = np.array([
        [0.0, 0.0,  0.0, 0.0],
        [0.3, 1.0,  1.0, 0.3],
        [0.4, 1.25, 1.1, 0.4],
        [0.0, 0.0,  0.0, 0.0],
    ])

    # column profiles (multiply the lung mask)
    flat  = np.array([1.0, 1.0, 1.0, 1.0])   # no extra column preference
    left  = np.array([1.2, 1.2, 0.8, 0.8])   # "/" ribs: image-left lung (patient's right)
    right = np.array([0.8, 0.8, 1.2, 1.2])   # "\" ribs: image-right lung
    heart = np.array([1.0, 0.6, 1.4, 0.5])   # Sobel x (bright-left -> dark-right) = heart/mediastinum
                                             # border against the left lung, column 2

    # filter: (reference lung-cell value t, strength a in logits at the reference value, column profile)
    design = {
        0:  (0.500,  0.0, flat),    # brightness: off (did not separate the classes in lung cells)
        1:  (0.020, -1.0, heart),   # Sobel x: sharp heart/mediastinal border -> normal
        2:  (0.030, -2.0, flat),    # Sobel y: crisp rib edges -> normal
        3:  (0.008, -0.5, flat),    # Laplacian: fine dark valleys between ribs -> normal
        4:  (0.004, -0.2, flat),    # Gabor 2.5 px, vertical lines
        5:  (0.004, -0.2, left),    # Gabor 2.5 px, "/" lines
        6:  (0.006, -0.4, flat),    # Gabor 2.5 px, horizontal lines
        7:  (0.004, -0.2, right),   # Gabor 2.5 px, "\" lines
        8:  (0.008, -0.3, flat),    # Gabor 4 px, vertical lines
        9:  (0.008, -0.5, left),    # Gabor 4 px, "/" lines (sloping ribs)
        10: (0.012, -1.0, flat),    # Gabor 4 px, horizontal lines (ribs)
        11: (0.008, -0.5, right),   # Gabor 4 px, "\" lines (sloping ribs)
        12: (0.010, -0.3, flat),    # Gabor 6 px, vertical lines
        13: (0.010, -0.6, left),    # Gabor 6 px, "/" rib stripes
        14: (0.014, -1.2, flat),    # Gabor 6 px, horizontal rib stripes
        15: (0.010, -0.6, right),   # Gabor 6 px, "\" rib stripes
    }

    weights = np.zeros(256, dtype=np.float64)
    for f in range(16):
        t, a, colprof = design[f]
        mask = lung * colprof[None, :]
        mask = mask / mask.sum()               # sums to 1 over the 16 cells
        w = (a / t) * mask
        weights[f * 16:(f + 1) * 16] = w.reshape(16)

    # Bias: constant placing the threshold between the summed edge contributions of the two
    # classes (about -12 normal, -8 pneumonia; midpoint about -10), slightly on the pneumonia side.
    bias = 10.5
    return weights, float(bias)
