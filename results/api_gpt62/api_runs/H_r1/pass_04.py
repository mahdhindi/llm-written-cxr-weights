# edit_v4.py
def edit(weight, bias):
    """Apply the Pass 4 edit to the original trained head."""
    new_weight = weight.copy()
    new_weight *= 0.25
    new_bias = 0.25 * bias - 3.0

    # Retain Pass 1.
    new_weight[[
        2004, 1764, 768, 789, 1813, 1739, 104, 584,
        1017, 1628, 2031, 820, 268, 339, 1902, 926,
        269, 629, 1338, 242, 2023, 829, 167, 1259,
    ]] += 0.25
    new_weight[[
        136, 1385, 499, 1249, 1399, 1808, 1171, 384,
        1878, 73, 781, 712, 1823, 1894, 565, 1269,
        811, 1631, 1044, 97, 415, 1633, 573, 899,
    ]] -= 0.25

    # Retain Pass 2; omit Pass 3.
    new_weight[[
        155, 1738, 1702, 1426, 853, 238,
        1355, 1873, 1908, 1423, 1953, 1758,
    ]] -= 0.5

    # Within each pair, the first feature has lower mean activity on normals.
    pairs = [
        (2023, 1006), (1457, 1220), (1708, 58),   (1549, 1593),
        (1842, 1350), (1867, 1550), (2024, 1033), (1416, 1354),
    ]
    for first, second in pairs:
        new_weight[first] += 0.5
        new_weight[second] -= 0.5

    return new_weight, new_bias
