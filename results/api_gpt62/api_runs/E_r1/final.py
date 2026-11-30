# edit_final.py
import math

def edit(weight, bias):
    new_weight = weight.copy()
    new_weight[new_weight < 0] = 0.0
    return new_weight, bias - math.log(1000.0)
