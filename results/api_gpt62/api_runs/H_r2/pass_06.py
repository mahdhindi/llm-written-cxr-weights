# edit_v6.py
def edit(weight, bias):
    """Apply the cumulative Pass 6 edit to the original trained layer."""
    new_weight = weight.copy()
    new_weight *= 0.5

    # Retained edits from Passes 1, 2, 3, and 5.
    new_weight[[
        2004, 1764, 768, 789, 1813, 1739, 104, 584,
        1017, 1628, 2031, 820, 268, 339, 1902, 926,
    ]] += 0.5
    new_weight[[
        136, 1385, 499, 1249, 1399, 1808, 1171, 384,
        1878, 73, 781, 712, 1823, 1894, 565, 1269,
    ]] -= 0.5
    new_weight[[
        571, 1139, 155, 1738, 1702, 1426, 853, 1355,
        238, 1873, 1253, 1221, 1281, 1053, 177, 331,
    ]] -= 0.5
    new_weight[[
        269, 629, 1338, 242, 2023, 829, 167, 1259,
        588, 1457, 1554, 438, 402, 2028, 403, 2024,
        1903, 1273, 1214, 1708, 1549, 695, 466, 1264,
        1842, 1416, 1175, 227, 1730, 553, 1245, 1867,
    ]] += 0.25
    new_weight[[51, 1935, 1876, 1363, 851, 947, 1611]] += 2.0
    new_weight[[1402, 679, 1193]] -= 2.0

    # Pass 6: (stronger separator, weaker separator), both higher on pneumonia.
    contrast_pairs = [
        (1101, 1006), (554, 792), (1619, 1617), (200, 581),
        (873, 1727), (864, 927), (1803, 1220), (1232, 1593),
        (1301, 1590), (1788, 1350), (1988, 1550), (1056, 1751),
    ]
    for stronger, weaker in contrast_pairs:
        new_weight[stronger] += 0.5
        new_weight[weaker] -= 0.5

    return new_weight, 0.5 * bias - 7.0
