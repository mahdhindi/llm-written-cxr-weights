# edit_v6.py
def edit(weight, bias):
    """Apply the cumulative Pass 6 edit to the original trained head."""
    new_weight = weight.copy()
    new_weight *= 0.25
    new_bias = 0.25 * bias - 5.0

    # Positive increments retained from Passes 1 and 5.
    new_weight[[
        2004, 1764, 768, 789, 1813, 1739, 104, 584,
        1017, 1628, 2031, 820, 268, 339, 1902, 926,
        269, 629, 1338, 242, 2023, 829, 167, 1259,
        588, 1554, 402, 403, 1903, 1273, 1214, 695,
        466, 1264, 1416, 227, 1245, 1508, 2042, 1454,
        744, 1313, 1801, 353, 1308, 122, 954, 1561,
        159, 702, 289, 984, 1453, 1925, 1559, 1712,
    ]] += 0.25

    # Negative increments retained from Passes 1 and 2.
    new_weight[[
        136, 1385, 499, 1249, 1399, 1808, 1171, 384,
        1878, 73, 781, 712, 1823, 1894, 565, 1269,
        811, 1631, 1044, 97, 415, 1633, 573, 899,
    ]] -= 0.25
    new_weight[[
        155, 1738, 1702, 1426, 853, 238,
        1355, 1873, 1908, 1423, 1953, 1758,
    ]] -= 0.5

    # Pass 6: reverse selected weights where both class means and
    # single-feature rankings point against the trained sign.
    new_weight[[51, 1935, 1876, 1363, 851, 1611]] = 1.0
    new_weight[[679, 1402, 1193, 659]] = -1.0

    return new_weight, new_bias
