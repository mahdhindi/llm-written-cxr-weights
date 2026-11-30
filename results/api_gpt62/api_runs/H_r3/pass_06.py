# edit_v6.py

def edit(weight, bias):
    """Apply the complete pass 6 edit to the original trained layer."""
    new_weight = weight.copy()
    new_weight *= 0.25

    pass1_pneumonia = [
        2004, 1764, 768, 789, 1813, 1739, 104, 584,
        1017, 1628, 2031, 820, 268, 339, 1902, 926,
        269, 629, 1338, 242, 2023, 829, 167, 1259,
    ]
    pass1_normal = [
        136, 1385, 499, 1249, 1399, 1808, 1171, 384,
        1878, 73, 781, 712, 1823, 1894, 565, 1269,
        811, 1631, 1044, 97, 415, 1633, 573, 899,
    ]
    pass4_pneumonia = [
        588, 1457, 1554, 438, 402, 2028, 403, 2024,
        1903, 1273, 1214, 1708, 1549, 695, 466, 1264,
        1842, 1416, 1175, 227, 1730, 553, 1245, 1867,
    ]
    rarely_silent_pneumonia = [
        1988, 1671, 197, 193, 118, 873,
        1914, 1619, 628, 413, 723, 5,
    ]

    new_weight[pass1_pneumonia] += 0.50
    new_weight[pass1_normal] -= 0.25
    new_weight[pass4_pneumonia] += 0.25
    new_weight[rarely_silent_pneumonia] += 0.50

    return new_weight, 0.25 * bias - 10.5
