"""Physical-axis Gram contracts matching environments with one free axis."""
from math import fsum
from .core import Core
from .matrix import multiply, transpose

def axis_gram(train, axis):
    if type(axis) is not int or not 0 <= axis < len(train.cores):
        raise ValueError('unknown tensor axis')
    core = train.cores[axis]
    if max(core.left, core.right, core.size) > 64 or any(max(c.left, c.right) > 64 for c in train.cores):
        raise ValueError('Gram construction exceeds bond budget')
    left = _environment(train.cores[:axis])
    reversed_cores = tuple(Core(c.right, c.size, c.left, tuple(c.at(a, k, b) for b in range(c.right)
                           for k in range(c.size) for a in range(c.left))) for c in reversed(train.cores[axis + 1:]))
    right = _environment(reversed_cores)
    blocks = [_block(core, k) for k in range(core.size)]
    weighted = [multiply(multiply(left, block), right) for block in blocks]
    return tuple(tuple(fsum(a*b for row, other in zip(w, v) for a, b in zip(row, other)) for v in blocks)
                 for w in weighted)

def _block(c, k):
    return [[c.at(a, k, b) for b in range(c.right)] for a in range(c.left)]

def _environment(cores):
    environment = [[1.0]]
    for core in cores:
        result = [[0.0] * core.right for _ in range(core.right)]
        for k in range(core.size):
            block = _block(core, k)
            local = multiply(multiply(transpose(block), environment), block)
            for i, row in enumerate(local):
                for j, value in enumerate(row):
                    result[i][j] += value
        environment = result
    return environment
