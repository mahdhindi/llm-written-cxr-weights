# edit_final.py

def edit(weight, bias):
    """Return the 84-feature final layer tested in practice pass 13."""
    new_weight = weight.copy()
    new_weight.fill(0.0)

    # 24 strongest pneumonia-associated features, then 12 rarely silent ones.
    new_weight[[
        2004, 1764, 768, 789, 1813, 1739, 104, 584,
        1017, 1628, 2031, 820, 268, 339, 1902, 926,
        269, 629, 1338, 242, 2023, 829, 167, 1259,
        1988, 1671, 197, 193, 118, 873, 1914, 1619,
        628, 413, 723, 5,
    ]] = 0.50

    # Additional pneumonia-associated features retained from pass 4.
    new_weight[[
        588, 1457, 1554, 438, 402, 2028, 403, 2024,
        1903, 1273, 1214, 1708, 1549, 695, 466, 1264,
        1842, 1416, 1175, 227, 1730, 553, 1245, 1867,
    ]] = 0.25

    # Higher activation on these features counts as evidence for normal.
    new_weight[[
        136, 1385, 499, 1249, 1399, 1808, 1171, 384,
        1878, 73, 781, 712, 1823, 1894, 565, 1269,
        811, 1631, 1044, 97, 415, 1633, 573, 899,
    ]] = -0.25

    return new_weight, -9.5
