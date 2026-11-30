# edit_v10.py
def edit(weight, bias):
    """Apply the Pass 10 edit to the original trained head."""
    new_weight = weight.copy()
    new_weight.fill(0.0)

    # Pass 9 weights, grouped by their retained values.
    new_weight[[2004, 1764, 768, 789, 1813, 1739, 104, 584]] = 1.25
    new_weight[[
        1017, 1628, 2031, 820, 268, 339, 1902, 926,
        269, 629, 1338, 242, 2023, 829, 167, 1259,
        588, 1554, 402, 403, 1903, 1273, 1214, 695,
        466, 1264, 1416, 227, 1245, 1508, 2042, 1454,
        744, 1313, 1801, 353, 1308, 122, 954, 1561,
        159, 702, 289, 984, 1453, 1925, 1559, 1712,
    ]] = 0.25

    new_weight[[136, 1385, 499, 1249, 1399, 1808, 1171, 384]] = -1.25
    new_weight[[
        1878, 73, 781, 712, 1823, 1894, 565, 1269,
        811, 1631, 1044, 97, 415, 1633, 573, 899,
    ]] = -0.25
    new_weight[[
        155, 1738, 1702, 1426, 853, 238,
        1355, 1873, 1908, 1423, 1953, 1758,
    ]] = -0.5

    # Pass 10: substantial pneumonia mean increases despite weaker rankings.
    new_weight[[896, 903, 704, 1832, 1946, 190]] = 1.0
    return new_weight, -9.0
