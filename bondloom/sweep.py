"""Move the orthogonality center right by absorbing the local remainder."""
from .core import Core
from .matrix import flat, multiply, rows
from .svd import thin_svd
from .train import Train

def left_normalize(train, max_side=64):
    cores = list(train.cores)
    for i in range(len(cores) - 1):
        a, b = cores[i:i + 2]
        svd = thin_svd(rows(a.values, a.right), max_side)
        rank = len(svd.values)
        transfer = [[value * s for value in row] for s, row in zip(svd.values, svd.vt)]
        cores[i] = Core(a.left, a.size, rank, flat(svd.u))
        cores[i + 1] = Core(rank, b.size, b.right, flat(multiply(transfer, rows(b.values, b.size * b.right))))
    return Train(tuple(cores))
