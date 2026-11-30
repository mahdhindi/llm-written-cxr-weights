# edit_v4.py
import math

def edit(weight, bias):
    new_weight = weight.copy()
    new_weight[new_weight < 0] *= 0.5
    new_bias = bias - math.log(1000.0)
    return new_weight, new_bias
