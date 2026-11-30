# edit_v4.py
def edit(weight, bias):
    """Apply the cumulative Pass 4 edit to the original trained layer."""
    new_weight = weight.copy()
    new_weight *= 0.5

    pass1_pneumonia = [
        2004, 1764, 768, 789, 1813, 1739, 104, 584,
        1017, 1628, 2031, 820, 268, 339, 1902, 926,
    ]
    pass1_normal = [
        136, 1385, 499, 1249, 1399, 1808, 1171, 384,
        1878, 73, 781, 712, 1823, 1894, 565, 1269,
    ]
    pass2_normal = [
        571, 1139, 155, 1738, 1702, 1426, 853, 1355,
        238, 1873, 1253, 1221, 1281, 1053, 177, 331,
    ]
    pass3_pneumonia = [
        269, 629, 1338, 242, 2023, 829, 167, 1259,
        588, 1457, 1554, 438, 402, 2028, 403, 2024,
        1903, 1273, 1214, 1708, 1549, 695, 466, 1264,
        1842, 1416, 1175, 227, 1730, 553, 1245, 1867,
    ]
    reference_features = [1615, 647, 706, 825, 919, 552, 503, 1774]

    new_weight[pass1_pneumonia] += 0.5
    new_weight[pass1_normal] -= 0.5
    new_weight[pass2_normal] -= 0.5
    new_weight[pass3_pneumonia] += 0.25
    new_weight[reference_features] -= 1.0

    new_bias = 0.5 * bias - 7.0 + 3.0
    return new_weight, new_bias
