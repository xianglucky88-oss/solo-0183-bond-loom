"""Core-vector contraction along the left or right boundary."""
from math import fsum

def push(vector, core, coordinate):
    return tuple(fsum(vector[a] * core.at(a, coordinate, b) for a in range(core.left)) for b in range(core.right))

def pull(core, vector, coordinate):
    return tuple(fsum(core.at(a, coordinate, b) * vector[b] for b in range(core.right)) for a in range(core.left))
