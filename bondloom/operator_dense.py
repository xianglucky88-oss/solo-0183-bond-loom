"""Import and export small matrices with explicit row-major axis ordering."""
from itertools import product
from math import prod
from .axes import coordinates, strides
from .decompose import compress
from .dense import DENSE_LIMIT, Dense
from .entry import value_at
from .operator_report import OperatorCompression
from .operators import Operator, paired_shape


def _paired_index(output, input, input_shape):
    return tuple(a * size + b for a, b, size in zip(output, input, input_shape, strict=True))


def operator_entry(operator, output, input):
    row = coordinates(operator.output_shape, output)
    column = coordinates(operator.input_shape, input)
    return value_at(operator.train, _paired_index(row, column, operator.input_shape))


def from_matrix(matrix, output_shape, input_shape, *, tolerance=0.0, rank_cap=32, relative=True):
    output, input, modes = paired_shape(output_shape, input_shape)
    if prod(modes) > DENSE_LIMIT:
        raise ValueError('dense operator conversion exceeds entry budget')
    matrix = tuple(tuple(row) for row in matrix)
    if len(matrix) != prod(output) or any(len(row) != prod(input) for row in matrix):
        raise ValueError('matrix dimensions do not match the operator axes')
    output_steps, input_steps = strides(output), strides(input)
    values = []
    for paired in product(*(range(size) for size in modes)):
        pairs = tuple(divmod(index, size) for index, size in zip(paired, input))
        row = sum(a * step for (a, _), step in zip(pairs, output_steps))
        column = sum(b * step for (_, b), step in zip(pairs, input_steps))
        values.append(matrix[row][column])
    report = compress(Dense(modes, values), tolerance, rank_cap, relative)
    return OperatorCompression(Operator(output, input, report.train), report)


def to_matrix(operator):
    if prod(operator.output_shape) * prod(operator.input_shape) > DENSE_LIMIT:
        raise ValueError('dense operator export exceeds entry budget')
    columns = tuple(product(*(range(size) for size in operator.input_shape)))
    return tuple(tuple(operator_entry(operator, row, column) for column in columns)
                 for row in product(*(range(size) for size in operator.output_shape)))
