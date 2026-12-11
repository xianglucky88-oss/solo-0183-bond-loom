"""Thin SVD work on the smaller side of a bounded unfolding."""
from dataclasses import dataclass
from math import hypot
from .jacobi import orthogonalize
from .matrix import transpose

@dataclass(frozen=True, slots=True)
class SVD:
    u: list
    values: tuple[float, ...]
    vt: list

def thin_svd(matrix, max_side=64):
    m, n = len(matrix), len(matrix[0])
    if min(m, n) > max_side or m * n > 131_072:
        raise ValueError('unfolding exceeds the exact local SVD budget')
    scale = max(abs(x) for row in matrix for x in row)
    if scale == 0:
        return SVD([[float(i == 0)] for i in range(m)], (0.0,), [[float(j == 0) for j in range(n)]])
    scaled = [[v / scale for v in row] for row in matrix]
    transposed = m < n
    data, rotations = orthogonalize(scaled if transposed else transpose(scaled))
    lengths = [hypot(*column) for column in data]
    order = sorted((i for i, s in enumerate(lengths) if s), key=lambda i: (-lengths[i], i))
    basis = [[x / lengths[i] for x in data[i]] for i in order]
    rotations = [rotations[i] for i in order]
    if transposed:
        return SVD(transpose(rotations), tuple(lengths[i] * scale for i in order), basis)
    return SVD(transpose(basis), tuple(lengths[i] * scale for i in order), rotations)
