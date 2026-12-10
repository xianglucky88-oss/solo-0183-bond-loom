"""Contract selected physical axes against signed weights."""
from math import fsum, isfinite
from .core import Core
from .sliceops import condition
from .train import Train

def marginal(train, per_axis):
    cores = list(train.cores)
    for axis, weights in per_axis.items():
        if type(axis) is not int or not 0 <= axis < len(cores):
            raise ValueError('unknown tensor axis')
        weights = tuple(weights)
        c = cores[axis]
        if len(weights) != c.size or not all(map(isfinite, weights)):
            raise ValueError('invalid axis weights')
        entries = tuple(fsum(w * c.at(a, k, b) for k, w in enumerate(weights))
                        for a in range(c.left) for b in range(c.right))
        cores[axis] = Core(c.left, 1, c.right, entries)
    return condition(Train(tuple(cores)), {axis: 0 for axis in per_axis})
