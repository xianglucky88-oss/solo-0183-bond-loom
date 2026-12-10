"""Fix coordinates using transfer matrices and close eliminated bonds."""
from .axes import coordinates
from .core import Core
from .entry import value_at
from .matrix import flat, multiply, rows
from .train import Train

def condition(train, fixed):
    if any(type(axis) is not int or not 0 <= axis < len(train.cores) for axis in fixed):
        raise ValueError('unknown tensor axis')
    for axis, pos in fixed.items():
        coordinates((train.shape[axis],), (pos,))
    if len(fixed) == len(train.cores):
        return value_at(train, tuple(fixed[i] for i in range(len(train.cores))))
    cores, transfer = [], None
    for axis, core in enumerate(train.cores):
        if axis in fixed:
            block = [[core.at(a, fixed[axis], b) for b in range(core.right)] for a in range(core.left)]
            transfer = block if transfer is None else multiply(transfer, block)
        elif transfer is None:
            cores.append(core)
        else:
            replacement = multiply(transfer, rows(core.values, core.size * core.right))
            cores.append(Core(len(transfer), core.size, core.right, flat(replacement)))
            transfer = None
    if transfer is not None:
        last = cores[-1]
        cores[-1] = Core(last.left, last.size, 1, flat(multiply(rows(last.values, last.right), transfer)))
    return Train(tuple(cores))
