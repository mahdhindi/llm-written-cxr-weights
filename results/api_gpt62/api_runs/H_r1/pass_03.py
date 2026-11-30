# edit_v3.py
def edit(weight, bias):
    """Apply the cumulative Pass 3 edit to the original trained head."""
    new_weight = weight.copy()
    new_weight *= 0.25
    new_bias = 0.25 * bias - 3.0

    # Pass 1: emphasize features from opposite ends of the separation report.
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

    # Pass 2: retain the rarely silent, normal-associated features.
    new_weight[[
        155, 1738, 1702, 1426, 853, 238,
        1355, 1873, 1908, 1423, 1953, 1758,
    ]] -= 0.5

    # Pass 3: contrast pneumonia-associated activity with reference activity.
    pneumonia_features = [1988, 873, 1914, 1619, 628, 200, 1056, 5]
    reference_features = [1615, 825, 919, 552, 647, 706, 503, 1881]
    new_weight[pneumonia_features] += 0.5
    new_weight[reference_features] -= 0.5

    return new_weight, new_bias
