"""Small real matrix products and reshaping for bond transforms."""
from math import fsum

def rows(values, width):
    return [list(values[i:i + width]) for i in range(0, len(values), width)]

def transpose(matrix):
    return [list(col) for col in zip(*matrix)]

def multiply(left, right):
    columns = transpose(right)
    return [[fsum(a * b for a, b in zip(row, col, strict=True)) for col in columns] for row in left]

def flat(matrix):
    return tuple(value for row in matrix for value in row)
