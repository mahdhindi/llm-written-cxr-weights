# head_v4.py
import numpy as np
import math

def make_head():
    """Return (weight, bias): weight = 2,048 numbers for features 0..2047, bias = one float."""
    weight = np.zeros(2048)

    # "Tight core": 19 + 19 features that were strong in BOTH batch 1 and batch 3
    # (pneumonia side: separation >= 0.75 in both; normal side: <= 0.21 in both;
    #  silent on fewer than half the images). Batch 2 was not used for this selection,
    # so it stays a clean test batch for this layer.

    # Global scale: 38 features instead of 93; 1.5 keeps the gap between the two
    # class-average logits near 7.5, where it was for the previous layer (no effect on AUROC).
    S = 1.5

    # ---- hand-chosen weight tiers (by typical numeric size of the feature; unchanged) ----
    W_LARGE = 0.15   # values around 1 or more
    W_MED   = 0.40   # values around 0.3 - 0.9
    W_SMALL = 1.00   # values around 0.1 - 0.3
    W_TINY  = 2.00   # values around 0.05 - 0.1
    W_MICRO = 4.00   # values below 0.05

    # ---- HIGHER ON PNEUMONIA (positive weights); comments = separation in (batch 1, batch 3) ----
    pos_large = [1133]                      # (.788,.779)
    pos_med   = [1808,                      # (.880,.869)
                 947,                       # (.793,.837)
                 2007,                      # (.831,.820)
                 101,                       # (.871,.816)
                 191,                       # (.757,.803)
                 868]                       # (.814,.782)
    pos_small = [1363,                      # (.887,.883)
                 902,                       # (.786,.813)
                 1346,                      # (.807,.807)
                 1401,                      # (.847,.778)
                 196,                       # (.771,.775)
                 956]                       # (.763,.768)
    pos_tiny  = [453,                       # (.856,.854)
                 1653,                      # (.854,.816)
                 230,                       # (.781,.807)
                 1261,                      # (.813,.769)
                 1157]                      # (.810,.758)
    pos_micro = [797]                       # (.750,.756)

    # ---- HIGHER ON NORMAL (negative weights); comments = separation in (batch 1, batch 3) ----
    neg_large = [1582,                      # (.101,.137)
                 1327,                      # (.126,.151)
                 1751,                      # (.130,.170)
                 573]                       # (.198,.170)
    neg_med   = [2043,                      # (.176,.130)
                 1766,                      # (.093,.148)
                 1514,                      # (.208,.168)
                 327,                       # (.144,.180)
                 1195,                      # (.173,.180)
                 1777,                      # (.175,.191)
                 1439,                      # (.189,.191)
                 1600,                      # (.167,.197)
                 186,                       # (.168,.198)
                 1209]                      # (.209,.209)
    neg_small = [1132,                      # (.166,.155)
                 1318,                      # (.187,.166)
                 373,                       # (.169,.171)
                 1621,                      # (.203,.200)
                 546]                       # (.142,.201)

    for i in pos_large:
        weight[i] = +W_LARGE * S
    for i in pos_med:
        weight[i] = +W_MED * S
    for i in pos_small:
        weight[i] = +W_SMALL * S
    for i in pos_tiny:
        weight[i] = +W_TINY * S
    for i in pos_micro:
        weight[i] = +W_MICRO * S

    for i in neg_large:
        weight[i] = -W_LARGE * S
    for i in neg_med:
        weight[i] = -W_MED * S
    for i in neg_small:
        weight[i] = -W_SMALL * S

    # Bias: by hand arithmetic the midpoint of the two class-average logits is near 0
    # before bias; +1.0 puts the cut-off about 1.0 below that midpoint, close to where
    # the previous layer's cut-off sat (the two fresh batches disagreed mildly on
    # whether that placement was too lenient, so it is kept).
    bias = 1.0
    return weight, bias
