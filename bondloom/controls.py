"""Resolve per-bond rank and absolute or relative error budgets."""
from math import isfinite, sqrt

def controls(number, tolerance, cap, scale, relative):
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError('invalid truncation tolerance')
    caps = (cap,) * number if type(cap) is int else tuple(cap)
    if len(caps) != number or any(type(c) is not int or not 1 <= c <= 64 for c in caps):
        raise ValueError('rank caps do not match train bonds')
    goal = tolerance * scale if relative else tolerance
    if not isfinite(goal):
        raise ValueError('unrepresentable error budget')
    return caps, goal / sqrt(max(1, number)), goal
