"""Axis identity, row-major strides and shape resource limits."""
from math import prod

def shape_of(shape):
    shape = tuple(shape)
    if not 1 <= len(shape) <= 12 or any(type(d) is not int or d < 1 or d > 4096 for d in shape):
        raise ValueError('invalid tensor axes')
    return shape

def coordinates(shape, index):
    index = tuple(index)
    if len(shape) != len(index) or any(type(i) is not int or not 0 <= i < d for i, d in zip(index, shape)):
        raise IndexError('coordinate outside tensor shape')
    return index

def strides(shape):
    return tuple(prod(shape[i+1:]) for i in range(len(shape)))
