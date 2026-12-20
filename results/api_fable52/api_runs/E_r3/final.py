# edit_final.py
import numpy as np
import math

def edit(weight, bias):
    """weight: numpy array of the 2,048 current weights; bias: float. Return (new_weight, new_bias)."""
    new_weight = weight.copy()          # all 2,048 weights left exactly as trained

    # The unedited network ranks images well (practice AUROC 0.981) but its P = 0.5
    # cut-off is misplaced: pneumonia images sit at logits of about +7 and above,
    # while normal images spread from about -9 to +9, so 58% of normals were called
    # pneumonia.  Shift every logit down by 6.6 so the cut-off falls in the region
    # where the two classes actually separate.  This does not change the ranking
    # (AUROC); it only repositions the decision point.
    shift = 6.6
    new_bias = float(bias) - shift

    # Weight edits tried in practice passes 2 and 3 (boosting negative weights;
    # boosting weights beyond the initialisation range) did not improve AUROC
    # and are deliberately not included.
    return new_weight, new_bias
