# edit_v1.py
import numpy as np
import math

def edit(weight, bias):
    """weight: numpy array of the 2,048 current weights; bias: float. Return (new_weight, new_bias)."""
    # 51 features that are clearly higher on pneumonia on the practice X-rays (separation >= 0.965)
    PNEUMONIA_GROUP = [
        2004, 1764, 768, 789, 1813, 1739, 104, 584, 1017, 1628,
        2031, 820, 268, 339, 1902, 926, 269, 629, 1338, 242,
        2023, 829, 167, 1259, 588, 1457, 1554, 438, 402, 2028,
        403, 2024, 1903, 1273, 1214, 1708, 1549, 695, 466, 1264,
        1842, 1416, 1175, 227, 1730, 553, 1245, 1867, 846, 1768,
        1508,
    ]
    # 51 features that are clearly higher on normal on the practice X-rays (separation <= 0.13)
    NORMAL_GROUP = [
        136, 1385, 499, 1249, 1399, 1808, 1171, 384, 1878, 73,
        781, 712, 1823, 1894, 565, 1269, 811, 1631, 1044, 97,
        415, 1633, 573, 899, 460, 1722, 114, 1805, 1746, 1000,
        1608, 988, 2034, 249, 672, 296, 1155, 793, 41, 571,
        500, 623, 169, 1048, 856, 822, 1139, 1085, 1635, 1929,
        1996,
    ]
    assert len(set(PNEUMONIA_GROUP)) == 51 and len(set(NORMAL_GROUP)) == 51
    assert not (set(PNEUMONIA_GROUP) & set(NORMAL_GROUP))

    W_PNEUMONIA = 0.10   # flat weight, chosen by design
    W_NORMAL = -0.10     # same size, opposite sign
    NEW_BIAS = -0.5      # centres the two class means around logit 0

    new_weight = np.zeros_like(weight)          # drop the trained head for this test
    for i in PNEUMONIA_GROUP:
        new_weight[i] = W_PNEUMONIA
    for i in NORMAL_GROUP:
        new_weight[i] = W_NORMAL
    new_bias = NEW_BIAS
    return new_weight, new_bias
