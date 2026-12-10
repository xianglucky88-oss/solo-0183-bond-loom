"""Choose the smallest feasible prefix and track a rank cap separately."""
from math import hypot

def select(values, tolerance, cap):
    tail = [0.0] * (len(values) + 1)
    for i in range(len(values) - 1, -1, -1):
        tail[i] = hypot(values[i], tail[i + 1])
    keep = min(cap, next(i for i in range(1, len(tail)) if tail[i] <= tolerance))
    return keep, tail[keep], tail[keep] > tolerance
