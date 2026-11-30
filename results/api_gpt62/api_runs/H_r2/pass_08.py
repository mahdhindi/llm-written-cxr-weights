# edit_v8.py
import numpy as np


def edit(weight, bias):
    """Build the Pass 7 layer and add 12 candidate pneumonia features."""
    new_weight = np.zeros_like(weight)

    new_weight[[
        2004, 1764, 768, 789, 1813, 1739, 104, 584,
        1017, 1628, 2031, 820, 268, 339, 1902, 926,
    ]] = 0.5

    new_weight[[
        136, 1385, 499, 1249, 1399, 1808, 1171, 384,
        1878, 73, 781, 712, 1823, 1894, 565, 1269,
        571, 1139, 155, 1738, 1702, 1426, 853, 1355,
        238, 1873, 1253, 1221, 1281, 1053, 177, 331,
    ]] = -0.5

    new_weight[[
        269, 629, 1338, 242, 2023, 829, 167, 1259,
        588, 1457, 1554, 438, 402, 2028, 403, 2024,
        1903, 1273, 1214, 1708, 1549, 695, 466, 1264,
        1842, 1416, 1175, 227, 1730, 553, 1245, 1867,
    ]] = 0.25

    new_weight[[51, 1935, 1876, 1363, 851, 947, 1611]] = 2.0
    new_weight[[1402, 679, 1193]] = -2.0

    # Pass 8: higher pneumonia means despite less consistent pairwise ranking.
    new_weight[[
        896, 903, 1946, 704, 190, 2005,
        1664, 1290, 630, 594, 1987, 1588,
    ]] = 0.5

    return new_weight, -5.0
