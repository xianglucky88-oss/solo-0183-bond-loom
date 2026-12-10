"""Paired physical input and output axes for matrix-product operators."""
from dataclasses import dataclass
from .axes import shape_of
from .core import Core
from .train import Train


def paired_shape(output, input):
    output, input = shape_of(output), shape_of(input)
    if len(output) != len(input):
        raise ValueError('operator input and output must have the same number of axes')
    modes = shape_of(tuple(a * b for a, b in zip(output, input)))
    return output, input, modes


@dataclass(frozen=True, slots=True)
class Operator:
    output_shape: tuple[int, ...]
    input_shape: tuple[int, ...]
    train: Train

    def __post_init__(self):
        output, input, modes = paired_shape(self.output_shape, self.input_shape)
        if self.train.shape != modes:
            raise ValueError('operator core sizes must match paired physical axes')
        object.__setattr__(self, 'output_shape', output)
        object.__setattr__(self, 'input_shape', input)

    @property
    def ranks(self):
        return self.train.ranks

    @property
    def storage(self):
        return self.train.storage


def separable_operator(factors):
    """Build a Kronecker product from a sequence of rectangular local matrices."""
    factors = tuple(tuple(tuple(row) for row in matrix) for matrix in factors)
    if not factors or any(not block or not block[0] or any(len(row) != len(block[0]) for row in block)
                          for block in factors):
        raise ValueError('each separable factor must be a nonempty rectangular matrix')
    output = tuple(len(matrix) for matrix in factors)
    input = tuple(len(matrix[0]) for matrix in factors)
    output, input, modes = paired_shape(output, input)
    cores = tuple(Core(1, size, 1, tuple(value for row in matrix for value in row))
                  for matrix, size in zip(factors, modes))
    return Operator(output, input, Train(cores))


def identity_operator(shape):
    shape = shape_of(shape)
    _, _, modes = paired_shape(shape, shape)
    cores = tuple(Core(1, mode, 1, tuple(float(i == j) for i in range(size) for j in range(size)))
                  for size, mode in zip(shape, modes))
    return Operator(shape, shape, Train(cores))


def diagonal_operator(train):
    _, _, modes = paired_shape(train.shape, train.shape)
    cores = []
    for core, mode in zip(train.cores, modes):
        if core.left * mode * core.right > 131_072:
            raise ValueError('diagonal operator core exceeds storage budget')
        values = tuple(core.at(a, i, b) if i == j else 0.0
                       for a in range(core.left) for i in range(core.size) for j in range(core.size)
                       for b in range(core.right))
        cores.append(Core(core.left, mode, core.right, values))
    return Operator(train.shape, train.shape, Train(tuple(cores)))
