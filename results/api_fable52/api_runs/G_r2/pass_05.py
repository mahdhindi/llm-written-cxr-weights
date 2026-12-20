# head_v5.py  (identical values to head_v3 / head_v4; re-run unchanged for a near-paired comparison with v1 on batch 2)
import numpy as np
import math

def make_head():
    """Return (weight, bias): weight = 2,048 numbers for features 0..2047, bias = one float."""
    weight = np.zeros(2048)

    # Hand-chosen magnitudes per activation-size bucket (design constants, unchanged since v1).
    W_LARGE = 0.03   # typical activation ~5-9
    W_MEDIUM = 0.15  # typical activation ~0.6-3
    W_SMALL = 0.30   # typical activation ~0.2-0.6
    W_TINY = 0.60    # typical activation < ~0.2

    # ---- Features HIGHER on pneumonia in the batch-1 and batch-2 reports (positive weight) ----
    pos_large = [184]
    pos_medium = [1945, 1133, 2007, 821, 590, 927]
    pos_small = [1808, 101, 868, 948, 947, 1346, 1401, 191,
                 2041, 1225, 956, 196, 211]
    pos_tiny = [1363, 709, 453, 1653, 1261, 1157, 1831, 1222, 902, 102,
                230, 128, 406, 1613, 1619, 1372,
                1538, 2024, 1350, 797, 1259, 1316, 1000, 1903, 337, 564,
                431, 1329, 1473, 98, 1481, 1664, 1946, 29]

    # ---- Features HIGHER on normal in the batch-1 and batch-2 reports (negative weight) ----
    neg_medium = [1582, 1327, 1751, 573, 1793, 327, 1617, 1110,
                  811, 243]
    neg_small = [1766, 1600, 186, 2043, 1439, 1375, 439, 1777, 1195,
                 423, 150, 1514, 1209, 672, 1438, 203, 1830,
                 1501, 781, 1951, 903, 1024, 1134, 1081, 491, 1739]
    neg_tiny = [546, 1659, 1132, 373, 1260, 1368, 429, 1744, 1318, 587,
                764, 1621, 284, 62, 1471, 447,
                436, 506, 379, 2022, 1708, 1925, 545, 1417]

    for i in pos_large:
        weight[i] = +W_LARGE
    for i in pos_medium:
        weight[i] = +W_MEDIUM
    for i in pos_small:
        weight[i] = +W_SMALL
    for i in pos_tiny:
        weight[i] = +W_TINY

    for i in neg_medium:
        weight[i] = -W_MEDIUM
    for i in neg_small:
        weight[i] = -W_SMALL
    for i in neg_tiny:
        weight[i] = -W_TINY

    # Bias unchanged from v3 (+1.0). Pass 3 was balanced (sens 0.879 / spec 0.865);
    # Pass 4 leaned slightly towards pneumonia (sens 0.932 / spec 0.908), not enough
    # evidence on a mostly in-sample batch to justify moving it.
    bias = 1.0
    return weight, bias
