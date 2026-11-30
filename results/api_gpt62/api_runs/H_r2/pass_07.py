# edit_v7.py
import numpy as np


def edit(weight, bias):
    """Use only the feature increments retained in Pass 5."""
    new_weight = np.zeros_like(weight)

    # Pass 1: features with the strongest separation in each direction.
    new_weight[[
        2004, 1764, 768, 789, 1813, 1739, 104, 584,
        1017, 1628, 2031, 820, 268, 339, 1902, 926,
    ]] = 0.5
    new_weight[[
        136, 1385, 499, 1249, 1399, 1808, 1171, 384,
        1878, 73, 781, 712, 1823, 1894, 565, 1269,
    ]] = -0.5

    # Pass 2: rarely silent features with higher activation on normal images.
    new_weight[[
        571, 1139, 155, 1738, 1702, 1426, 853, 1355,
        238, 1873, 1253, 1221, 1281, 1053, 177, 331,
    ]] = -0.5

    # Pass 3: a broader group with higher activation on pneumonia images.
    new_weight[[
        269, 629, 1338, 242, 2023, 829, 167, 1259,
        588, 1457, 1554, 438, 402, 2028, 403, 2024,
        1903, 1273, 1214, 1708, 1549, 695, 466, 1264,
        1842, 1416, 1175, 227, 1730, 553, 1245, 1867,
    ]] = 0.25

    # Pass 5: features whose trained signs opposed their practice separation.
    new_weight[[51, 1935, 1876, 1363, 851, 947, 1611]] = 2.0
    new_weight[[1402, 679, 1193]] = -2.0

    return new_weight, -4.0
