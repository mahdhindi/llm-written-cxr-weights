# edit_final.py
import numpy as np


def edit(weight, bias):
    """Reproduce the tested Pass 9 final layer from the original layer."""
    new_weight = np.zeros_like(weight)

    # Pass 1: strongest individual pneumonia and normal separators.
    new_weight[[
        2004, 1764, 768, 789, 1813, 1739, 104, 584,
        1017, 1628, 2031, 820, 268, 339, 1902, 926,
    ]] = 0.5

    new_weight[[
        136, 1385, 499, 1249, 1399, 1808, 1171, 384,
        1878, 73, 781, 712, 1823, 1894, 565, 1269,
    ]] = -0.5

    # Pass 2: normal-associated features that are rarely silent.
    new_weight[[
        571, 1139, 155, 1738, 1702, 1426, 853, 1355,
        238, 1873, 1253, 1221, 1281, 1053, 177, 331,
    ]] = -0.5

    # Pass 3: additional strong pneumonia separators, at smaller weight.
    new_weight[[
        269, 629, 1338, 242, 2023, 829, 167, 1259,
        588, 1457, 1554, 438, 402, 2028, 403, 2024,
        1903, 1273, 1214, 1708, 1549, 695, 466, 1264,
        1842, 1416, 1175, 227, 1730, 553, 1245, 1867,
    ]] = 0.25

    # Pass 5: practice separation and means opposed the trained signs.
    new_weight[[51, 1935, 1876, 1363, 851, 947, 1611]] = 2.0
    new_weight[[1402, 679, 1193]] = -2.0

    # Pass 8: complementary pneumonia-associated features.
    new_weight[[
        896, 903, 1946, 704, 190, 2005,
        1664, 1290, 630, 594, 1987, 1588,
    ]] = 0.5

    # Pass 9: often silent, with very low mean activation on pneumonia.
    new_weight[[
        93, 1074, 480, 1123, 25, 1896, 543, 740,
        1528, 1218, 826, 660, 1360, 1926, 1342, 451,
    ]] = -1.0

    return new_weight, -5.0
