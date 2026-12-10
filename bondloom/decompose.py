"""Successive TT-SVD with a global Frobenius truncation budget."""
from math import hypot
from .controls import controls
from .core import Core
from .report import Compression
from .train import Train
from .unfolding import cut_left

def compress(tensor, tolerance=0.0, rank_cap=32, relative=True):
    caps, local, goal = controls(len(tensor.shape) - 1, tolerance, rank_cap, hypot(*tensor.values), relative)
    block, left, cores, cuts = tensor.values, 1, [], []
    for axis, (size, limit) in enumerate(zip(tensor.shape, caps)):
        core, block, cut = cut_left(block, left, size, axis, local, limit)
        cores.append(core)
        cuts.append(cut)
        left = cut.rank
    cores.append(Core(left, tensor.shape[-1], 1, block))
    return Compression(Train(tuple(cores)), tuple(cuts), goal)
