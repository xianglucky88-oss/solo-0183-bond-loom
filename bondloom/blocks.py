"""Read a bounded rectangular block without allocating outside coordinates."""
from itertools import product
from math import prod
from .dense import DENSE_LIMIT, Dense
from .entry import value_at

def read_block(train, bounds, limit=DENSE_LIMIT):
    bounds = tuple(bounds)
    if len(bounds) != len(train.shape) or any(not 0 <= lo < hi <= size for (lo, hi), size in zip(bounds, train.shape)):
        raise ValueError('block outside train axes')
    shape = tuple(hi - lo for lo, hi in bounds)
    if prod(shape) > min(limit, DENSE_LIMIT):
        raise ValueError('block exceeds reconstruction budget')
    return Dense(shape, tuple(value_at(train, point) for point in product(*(range(a, b) for a, b in bounds))))
