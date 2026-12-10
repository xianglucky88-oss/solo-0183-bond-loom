"""Measure deviations of left and right unfolded basis Gram matrices."""
from math import hypot
from .matrix import multiply, rows, transpose

def orthogonality(core, right=False):
    if right:
        block = rows(core.values, core.size * core.right)
        gram = multiply(block, transpose(block))
    else:
        block = rows(core.values, core.right)
        gram = multiply(transpose(block), block)
    return hypot(*(value - (i == j) for i, row in enumerate(gram) for j, value in enumerate(row)))
