"""Transpose dense input while preserving old-to-new coordinate meaning."""
from itertools import product
from .axes import strides
from .dense import Dense

def permute(tensor, order):
    order = tuple(order)
    if sorted(order) != list(range(len(tensor.shape))):
        raise ValueError('expected a full axis permutation')
    shape = tuple(tensor.shape[i] for i in order)
    old_steps = strides(tensor.shape)
    steps = tuple(old_steps[i] for i in order)
    return Dense(shape, tuple(tensor.values[sum(i * step for i, step in zip(point, steps))]
                 for point in product(*(range(s) for s in shape))))
