"""Inspect train norm and differences under consistent coordinates."""
from math import sqrt
from .inner import inner
from .addition import combine

def norm(train):
    return sqrt(max(0.0, inner(train, train)))

def distance(left, right):
    return norm(combine(left, right, -1))
