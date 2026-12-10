"""Bound reconstruction independently of the compact train size."""
from itertools import product
from math import prod
from .dense import DENSE_LIMIT, Dense
from .entry import value_at

def materialize(train, limit=DENSE_LIMIT):
    if prod(train.shape) > min(limit, DENSE_LIMIT):
        raise ValueError('dense reconstruction exceeds budget')
    return Dense(train.shape, tuple(value_at(train, p) for p in product(*(range(s) for s in train.shape))))
