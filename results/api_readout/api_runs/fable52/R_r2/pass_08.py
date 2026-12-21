# readout_v6.py  (version 5 edge weights + brightness on the central lung cells; practice pass 8)
import numpy as np
import math

def make_readout():
    """Return (weights, bias): 256 numbers in feature order (filter * 16 + row * 4 + col), and one number."""
    # Lung mask on the 4x4 grid for the edge/texture filters. Rows 0 and 3 (neck/shoulders/abdomen
    # and the black letterbox bars, a hospital artefact) get zero weight. Concentrated on the central
    # columns (always chest; perihilar and medial lung), lower lung row somewhat heavier; lateral
    # columns (arms, skin edges, markers, framing) keep only a small weight.
    lung = np.array([
        [0.0, 0.0,  0.0, 0.0],
        [0.3, 1.0,  1.0, 0.3],
        [0.4, 1.25, 1.1, 0.4],
        [0.0, 0.0,  0.0, 0.0],
    ])

    # Brightness mask (v6 test): central lung cells only; heart cell (row 2, col 2) at half weight
    # because it is bright in every child. Lateral cells excluded: their brightness depends on framing.
    central_bright = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 1.0, 0.0],
        [0.0, 1.0, 0.5, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ])

    # column profiles (multiply the mask)
    flat  = np.array([1.0, 1.0, 1.0, 1.0])   # no extra column preference
    left  = np.array([1.2, 1.2, 0.8, 0.8])   # "/" ribs: image-left lung (patient's right)
    right = np.array([0.8, 0.8, 1.2, 1.2])   # "\" ribs: image-right lung
    heart = np.array([1.0, 0.6, 1.4, 0.5])   # Sobel x (bright-left -> dark-right) = heart/mediastinum
                                             # border against the left lung, column 2

    # filter: (reference cell value t, strength a in logits at the reference value, column profile, mask)
    design = {
        0:  (0.500, +5.0, flat,  central_bright),  # brightness: opacity / exposure normaliser (TEST)
        1:  (0.020, -1.0, heart, lung),   # Sobel x: sharp heart/mediastinal border -> normal
        2:  (0.030, -2.0, flat,  lung),   # Sobel y: crisp rib edges -> normal
        3:  (0.008, -0.5, flat,  lung),   # Laplacian: fine dark valleys between ribs -> normal
        4:  (0.004, -0.2, flat,  lung),   # Gabor 2.5 px, vertical lines
        5:  (0.004, -0.2, left,  lung),   # Gabor 2.5 px, "/" lines
        6:  (0.006, -0.4, flat,  lung),   # Gabor 2.5 px, horizontal lines
        7:  (0.004, -0.2, right, lung),   # Gabor 2.5 px, "\" lines
        8:  (0.008, -0.3, flat,  lung),   # Gabor 4 px, vertical lines
        9:  (0.008, -0.5, left,  lung),   # Gabor 4 px, "/" lines (sloping ribs)
        10: (0.012, -1.0, flat,  lung),   # Gabor 4 px, horizontal lines (ribs)
        11: (0.008, -0.5, right, lung),   # Gabor 4 px, "\" lines (sloping ribs)
        12: (0.010, -0.3, flat,  lung),   # Gabor 6 px, vertical lines
        13: (0.010, -0.6, left,  lung),   # Gabor 6 px, "/" rib stripes
        14: (0.014, -1.2, flat,  lung),   # Gabor 6 px, horizontal rib stripes
        15: (0.010, -0.6, right, lung),   # Gabor 6 px, "\" rib stripes
    }

    weights = np.zeros(256, dtype=np.float64)
    for f in range(16):
        t, a, colprof, base = design[f]
        mask = base * colprof[None, :]
        mask = mask / mask.sum()               # sums to 1 over the 16 cells
        w = (a / t) * mask
        weights[f * 16:(f + 1) * 16] = w.reshape(16)

    # Bias: edge contributions on this practice set average about -12.0 (normal) and -8.2 (pneumonia),
    # midpoint about -10.1; central brightness guessed at about 0.55, i.e. about +5.5 logits.
    # 10.1 - 5.5, plus 0.2 towards pneumonia (the more common class).
    bias = 4.8
    return weights, float(bias)
