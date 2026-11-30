# edit_v1.py
def edit(weight, bias):
    """Return the edited final-layer weights and bias."""
    new_weight = weight.copy()
    new_weight *= 0.5

    higher_on_pneumonia = [
        2004, 1764, 768, 789, 1813, 1739, 104, 584,
        1017, 1628, 2031, 820, 268, 339, 1902, 926,
    ]
    higher_on_normal = [
        136, 1385, 499, 1249, 1399, 1808, 1171, 384,
        1878, 73, 781, 712, 1823, 1894, 565, 1269,
    ]

    new_weight[higher_on_pneumonia] += 0.5
    new_weight[higher_on_normal] -= 0.5
    new_bias = 0.5 * bias - 4.0
    return new_weight, new_bias
