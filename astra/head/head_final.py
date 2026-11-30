# head_final.py
import numpy as np

def make_head():
    """Return a 2,048-element weight array and one float bias."""
    weight = np.zeros(2048, dtype=np.float64)

    # Consistently useful features with retained hand-picked amplification.
    weight[1363] = 4.0
    weight[1766] = -2.0

    # Original pneumonia-associated features.
    # The tested amplification of f453 was rejected.
    weight[[1808, 101, 453, 1653, 1401, 709, 2007]] = 1.0

    # Original normal-associated features.
    weight[[423, 546, 1659]] = -1.0

    # Larger activations receive a shared quarter-strength coefficient.
    weight[[1582, 1327, 1751, 327]] = -0.25

    # Eight additions retained after practice comparisons.
    weight[[868, 947, 948, 1346]] = 0.5
    weight[[1132, 373, 1260, 1600]] = -0.5

    # Final pair of retained additions.
    weight[902] = 0.5
    weight[2043] = -0.5

    # Restore the tested zero bias; reject the +0.25 offset.
    bias = 0.0
    return weight, bias