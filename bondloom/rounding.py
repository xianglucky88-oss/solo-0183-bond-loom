"""Recompress a train by alternating orthogonal normalization and right cuts."""
from math import hypot
from .controls import controls
from .core import Core
from .matrix import flat, multiply, rows
from .report import Compression
from .right_cut import cut_right
from .sweep import left_normalize
from .train import Train

# The public SVD budget keeps Jacobi work bounded for the dense TT-SVD path.
# Recompression operates on existing Core arrays (each at most 131_072 entries)
# and only ever emits ranks within the caller's cap (<= 64), so the normalization
# and cut unfoldings may use the full Core-shaped workspace instead of rejecting
# an equivalent high-bond representation before the gauge is canonicalized.
ROUND_SVD_MAX_SIDE = 4096


def round_train(train, tolerance=0.0, rank_cap=32, relative=True):
    cores = list(left_normalize(train, ROUND_SVD_MAX_SIDE).cores)
    caps, local, goal = controls(len(cores) - 1, tolerance, rank_cap, hypot(*cores[-1].values), relative)
    cuts = []
    for i in range(len(cores) - 1, 0, -1):
        transfer, cores[i], cut = cut_right(cores[i], i - 1, local, caps[i - 1], ROUND_SVD_MAX_SIDE)
        cuts.append(cut)
        a = cores[i - 1]
        cores[i - 1] = Core(a.left, a.size, cut.rank, flat(multiply(rows(a.values, a.right), transfer)))
    return Compression(Train(tuple(cores)), tuple(reversed(cuts)), goal)
