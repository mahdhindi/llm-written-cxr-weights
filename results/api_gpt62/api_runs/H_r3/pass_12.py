# edit_v12.py

def edit(weight, bias):
    """Return the pass 8 layer with twelve additional positive weights."""
    new_weight = weight.copy()
    new_weight.fill(0.0)

    # Pass 8 weights.
    new_weight[[
        2004, 1764, 768, 789, 1813, 1739, 104, 584,
        1017, 1628, 2031, 820, 268, 339, 1902, 926,
        269, 629, 1338, 242, 2023, 829, 167, 1259,
        1988, 1671, 197, 193, 118, 873, 1914, 1619,
        628, 413, 723, 5,
    ]] = 0.50

    new_weight[[
        588, 1457, 1554, 438, 402, 2028, 403, 2024,
        1903, 1273, 1214, 1708, 1549, 695, 466, 1264,
        1842, 1416, 1175, 227, 1730, 553, 1245, 1867,
    ]] = 0.25

    new_weight[[
        136, 1385, 499, 1249, 1399, 1808, 1171, 384,
        1878, 73, 781, 712, 1823, 1894, 565, 1269,
        811, 1631, 1044, 97, 415, 1633, 573, 899,
    ]] = -0.25

    # Frequently active in both classes, with higher values on pneumonia.
    new_weight[[
        200, 1056, 1803, 127, 554, 756,
        1898, 1232, 1301, 1788, 1101, 1833,
    ]] = 0.50

    return new_weight, -13.5
