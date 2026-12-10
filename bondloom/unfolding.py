"""Reshape and partition a single SVD for left-to-right TT-SVD."""
from .core import Core
from .matrix import flat, rows
from .rank import select
from .report import Cut
from .svd import thin_svd

def cut_left(block, left, size, axis, tolerance, cap):
    width = len(block) // (left * size)
    svd = thin_svd(rows(block, width))
    rank, error, capped = select(svd.values, tolerance, cap)
    core = Core(left, size, rank, flat(row[:rank] for row in svd.u))
    carried = flat([value * singular for value in row] for row, singular in zip(svd.vt[:rank], svd.values[:rank]))
    return core, carried, Cut(axis, rank, error, capped)
