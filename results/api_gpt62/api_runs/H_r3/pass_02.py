# edit_v2.py

def edit(weight, bias):
    """Apply the complete pass 2 edit to the original trained layer."""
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
    rarely_silent_normal = [155, 1738, 1702, 1426, 853, 238, 1355, 1873]

    new_weight[pass1_pneumonia] += 0.50
    new_weight[pass1_normal] -= 0.25
    new_weight[rarely_silent_normal] -= 1.0

    return new_weight, 0.25 * bias - 5.0
