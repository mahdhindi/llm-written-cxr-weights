# edit_v2.py
import numpy as np
import math

def edit(weight, bias):
    """Retain pass 1 and give broad, uniform boosts to the strongest separators."""
    new_weight = weight.copy()

    pneumonia_direction_conflicts = [
        51, 1935, 1876, 1363, 851, 947, 520, 1611,
        1667, 1476, 809, 1346, 1298, 205, 1774, 251
    ]
    normal_direction_conflicts = [
        920, 1160, 752, 659, 1193, 679, 1402
    ]
    for i in pneumonia_direction_conflicts + normal_direction_conflicts:
        new_weight[i] = 0.0

    # Consistently higher on pneumonia, with separation approximately 0.96-0.98.
    strong_pneumonia = [
        2004, 1764, 768, 789, 1813, 1739, 104, 584,
        1017, 1628, 2031, 820, 268, 339, 1902, 926,
        269, 629, 1338, 242, 2023, 829, 167, 1259,
        588, 1457, 1554, 438, 402, 2028, 403, 2024,
        1903, 1273, 1214, 1708, 1549, 695, 466, 1264,
        1842, 1416, 1175, 227, 1730, 553, 1245, 1867,
        846, 1768, 1508, 2042, 1454, 744, 1313, 1510,
        1801, 353, 1308, 122, 954, 1561, 159, 702,
        289, 984, 1453, 1145, 1925, 1353, 1559, 1938,
        1712, 983, 641, 1988, 1671, 446, 1645, 307,
        1745, 1685, 1749, 1165, 1487, 831, 1684, 322,
        197, 193, 149, 340, 118, 1020, 1583, 615
    ]

    # Consistently higher on normal, with separation approximately 0.04-0.14.
    strong_normal = [
        136, 1385, 1249, 1399, 1808, 1171, 384, 1878,
        73, 781, 712, 1823, 565, 1894, 1631, 811,
        1269, 1044, 97, 415, 1633, 573, 899, 114,
        1722, 1805, 1746, 1608, 988, 2034, 249, 296,
        672, 1155, 793, 41, 500, 571, 623, 1048,
        169, 856, 822, 1139, 1085, 1635, 1929, 1996,
        801, 1151, 1776, 1295, 1336, 2012, 437, 985,
        637, 1826, 1869, 1888, 973, 394, 407, 1471,
        155, 582, 1897, 608, 1707, 1626, 922, 1439,
        1373, 331, 67, 1332, 740, 2001, 621, 1525,
        1738, 177, 1379, 376, 2006, 1892, 1268, 315,
        1442, 149, 1037, 1059, 1419, 1792, 338, 113,
        1702, 455, 675, 1253
    ]

    for i in strong_pneumonia:
        new_weight[i] += 0.06
    for i in strong_normal:
        new_weight[i] -= 0.06

    new_bias = bias - 4.0
    return new_weight, new_bias
