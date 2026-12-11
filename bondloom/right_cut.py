"""Truncate a right-normalized core and return its left transfer."""
from .core import Core
from .matrix import flat, rows
from .rank import select
from .report import Cut
from .svd import thin_svd

def cut_right(core, axis, tolerance, cap, max_side=64):
    svd = thin_svd(rows(core.values, core.size * core.right), max_side)
    rank, error, capped = select(svd.values, tolerance, cap)
    carry = [[row[i] * svd.values[i] for i in range(rank)] for row in svd.u]
    kept = Core(rank, core.size, core.right, flat(svd.vt[:rank]))
    return carry, kept, Cut(axis, rank, error, capped)
