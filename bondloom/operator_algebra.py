"""Contract operator bonds and physical channels without expanding global matrices."""
from math import fsum
from .addition import combine
from .core import Core
from .operators import Operator, paired_shape
from .train import Train


def adjoint(operator):
    cores = []
    for core, outs, ins in zip(operator.train.cores, operator.output_shape, operator.input_shape):
        values = tuple(core.at(a, i * ins + j, b)
                       for a in range(core.left) for j in range(ins) for i in range(outs) for b in range(core.right))
        cores.append(Core(core.left, core.size, core.right, values))
    return Operator(operator.input_shape, operator.output_shape, Train(tuple(cores)))


def _paired_bond(left, right, mode, middle, term_limit):
    rows, cols = left.left * right.left, left.right * right.right
    entries = rows * mode * cols
    if entries > 131_072 or entries * middle > term_limit:
        raise ValueError('operator contraction exceeds workspace or term budget')
    return rows, cols, entries * middle


def apply_operator(operator, train, *, term_limit=12_000_000):
    if operator.input_shape != train.shape:
        raise ValueError('operator input axes must match the tensor')
    if type(term_limit) is not int or term_limit < 1:
        raise ValueError('contraction term limit must be positive')
    cores = []
    for a, b, outs, ins in zip(operator.train.cores, train.cores, operator.output_shape, operator.input_shape):
        left, right, work = _paired_bond(a, b, outs, ins, term_limit)
        term_limit -= work
        values = []
        for row in range(left):
            x, y = divmod(row, b.left)
            for i in range(outs):
                for column in range(right):
                    z, w = divmod(column, b.right)
                    values.append(fsum(a.at(x, i * ins + j, z) * b.at(y, j, w) for j in range(ins)))
        cores.append(Core(left, outs, right, tuple(values)))
    return Train(tuple(cores))


def compose_operators(outer, inner, *, term_limit=12_000_000):
    if outer.input_shape != inner.output_shape:
        raise ValueError('composition requires matching intermediate axes')
    if type(term_limit) is not int or term_limit < 1:
        raise ValueError('contraction term limit must be positive')
    output, input, modes = paired_shape(outer.output_shape, inner.input_shape)
    cores = []
    for a, b, ins, mode, middle in zip(outer.train.cores, inner.train.cores, input, modes, outer.input_shape):
        left, right, work = _paired_bond(a, b, mode, middle, term_limit)
        term_limit -= work
        values = []
        for row in range(left):
            x, y = divmod(row, b.left)
            for paired in range(mode):
                i, j = divmod(paired, ins)
                for column in range(right):
                    z, w = divmod(column, b.right)
                    values.append(fsum(a.at(x, i * middle + k, z) * b.at(y, k * ins + j, w)
                                       for k in range(middle)))
        cores.append(Core(left, mode, right, tuple(values)))
    return Operator(output, input, Train(tuple(cores)))


def combine_operators(left, right, coefficient=1.0):
    if left.output_shape != right.output_shape or left.input_shape != right.input_shape:
        raise ValueError('operator sum requires matching input and output axes')
    return Operator(left.output_shape, left.input_shape, combine(left.train, right.train, coefficient))
