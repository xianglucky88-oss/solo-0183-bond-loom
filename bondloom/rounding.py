"""Recompress a train by alternating orthogonal normalization and right cuts."""
from math import hypot
from .controls import controls
from .core import Core
from .matrix import flat, multiply, rows
from .report import Compression
from .right_cut import cut_right
from .sweep import left_normalize
from .train import Train

def round_train(train, tolerance=0.0, rank_cap=32, relative=True):
    cores = list(left_normalize(train).cores)
    caps, local, goal = controls(len(cores) - 1, tolerance, rank_cap, hypot(*cores[-1].values), relative)
    cuts = []
    for i in range(len(cores) - 1, 0, -1):
        transfer, cores[i], cut = cut_right(cores[i], i - 1, local, caps[i - 1])
        cuts.append(cut)
        a = cores[i - 1]
        cores[i - 1] = Core(a.left, a.size, cut.rank, flat(multiply(rows(a.values, a.right), transfer)))
    return Compression(Train(tuple(cores)), tuple(reversed(cuts)), goal)
