"""Inspect train norm and differences under consistent coordinates.

``distance`` is the original train-to-train Frobenius query.  Two equivalent
representations may live in very different gauges (adjacent cores scaled by
wildly different factors) and two close trains can differ by a weak direction
whose energy sits far below the scale of the individual cores.  The previous
implementation formed a direct-sum difference train and squared its transfer
contraction, which cancels large block terms and could report a spurious floor
or an exact zero for a real difference.

The query now keeps the two chains separate and uses three tiers:

* identical validated chains are exactly equal;
* for tensors inside the dense reconstruction budget, coordinates are
  reconstructed independently and compared elementwise (a ``hypot`` Frobenius
  reading that preserves subnormal differences), refined by an independent
  high-precision element contraction when the chain is small enough;
* for chains that cannot be expanded densely, a bounded transfer contraction
  on the original bonds is used (never a dense tensor and never a doubled
  direct-sum bond that could trip the workspace guard).
"""
from decimal import Decimal, localcontext
from itertools import product
from math import hypot, prod, sqrt

from .dense import DENSE_LIMIT
from .inner import inner
from .materialize import materialize
from .matrix import multiply, transpose

# Transfer-work estimate below which the high-precision transfer contraction
# is cheap enough on the non-dense tier.
_DECIMAL_WORK_LIMIT = 1_500_000
# Approximate per-coordinate Decimal transition budget for the elementwise
# high-precision distance on the dense tier.
_DECIMAL_ELEMENT_WORK = 1_000_000
_DECIMAL_PRECISION = 70


def norm(train):
    return sqrt(max(0.0, inner(train, train)))


def _shape_product(train):
    return prod(train.shape)


def _work_estimate(left, right):
    total = 0
    for a, b in zip(left.cores, right.cores, strict=True):
        total += (a.left * b.left * max(a.right, b.right) * a.size
                  + a.right * b.left * b.right * a.size)
    return total


def _dense_distance(left, right):
    """Elementwise Frobenius distance after bounded reconstruction.

    Reconstructing the two trains independently and comparing coordinates
    avoids the block cancellation of a direct-sum self-contraction.  ``hypot``
    keeps subnormal-scale differences representable instead of squaring them
    to zero.  Power-of-two gauge redistributions reconstruct to the same floats,
    so exact equivalents yield exactly zero here.
    """
    first = materialize(left)
    second = materialize(right)
    return hypot(*(x - y for x, y in zip(first.values, second.values, strict=True)))


def _decimal_value(train, coordinate):
    """Independent high-precision evaluation of one coordinate."""
    environment = {0: Decimal(1)}
    for core, axis in zip(train.cores, coordinate, strict=True):
        following = {}
        for left_index, accumulated in environment.items():
            for right_index in range(core.right):
                value = Decimal(core.at(left_index, axis, right_index))
                following[right_index] = following.get(right_index, Decimal(0)) + accumulated * value
        environment = following
    return environment[0]


def _decimal_element_distance(left, right):
    """High-precision Frobenius distance over independently evaluated elements."""
    with localcontext() as context:
        context.prec = _DECIMAL_PRECISION
        coordinates = product(*(range(size) for size in left.shape))
        total = Decimal(0)
        for coordinate in coordinates:
            difference = _decimal_value(left, coordinate) - _decimal_value(right, coordinate)
            total += difference * difference
        if total <= 0:
            return 0.0
        return float(total.sqrt())


def _decimal_multiply(left, right):
    columns = list(zip(*right, strict=True))
    zero = Decimal(0)
    return [[sum((x * y for x, y in zip(row, col, strict=True)), zero)
             for col in columns] for row in left]


def _decimal_inner(left, right):
    """High-precision transfer inner product of two chains (no dense tensor)."""
    with localcontext() as context:
        context.prec = _DECIMAL_PRECISION
        environment = [[Decimal(1)]]
        for a, b in zip(left.cores, right.cores, strict=True):
            following = [[Decimal(0) for _ in range(b.right)] for _ in range(a.right)]
            for k in range(a.size):
                left_block = [[Decimal(a.at(i, k, j)) for j in range(a.right)]
                              for i in range(a.left)]
                right_block = [[Decimal(b.at(i, k, j)) for j in range(b.right)]
                               for i in range(b.left)]
                local = _decimal_multiply(_decimal_multiply(transpose(left_block), environment),
                                         right_block)
                for i, row in enumerate(local):
                    for j, value in enumerate(row):
                        following[i][j] += value
            environment = following
        return environment[0][0]


def _decimal_transfer_distance(left, right):
    with localcontext() as context:
        context.prec = _DECIMAL_PRECISION
        squared = (_decimal_inner(left, left)
                   + _decimal_inner(right, right)
                   - Decimal(2) * _decimal_inner(left, right))
        if squared <= 0:
            return 0.0
        return float(squared.sqrt())


def _float_inner_chain(left, right):
    """Transfer contraction without the hard workspace rejection.

    Every core dimension is already validated by ``Core``/``Train`` and the
    contraction only allocates matrices bounded by those core arrays; the
    distance query must remain usable when a combined direct-sum train would
    double the bonds past the old workspace guard.
    """
    environment = [[1.0]]
    for a, b in zip(left.cores, right.cores, strict=True):
        following = [[0.0] * b.right for _ in range(a.right)]
        for k in range(a.size):
            left_block = [[a.at(i, k, j) for j in range(a.right)] for i in range(a.left)]
            right_block = [[b.at(i, k, j) for j in range(b.right)] for i in range(b.left)]
            local = multiply(multiply(transpose(left_block), environment), right_block)
            for i, row in enumerate(local):
                for j, value in enumerate(row):
                    following[i][j] += value
        environment = following
    return environment[0][0]


def _chain_distance(left, right):
    squared = (_float_inner_chain(left, left)
                + _float_inner_chain(right, right)
                - 2.0 * _float_inner_chain(left, right))
    return sqrt(squared) if squared > 0.0 else 0.0


def _element_decimal_work(left, right):
    coordinates = _shape_product(left)
    transitions = sum(core.left * core.right for core in left.cores)
    transitions += sum(core.left * core.right for core in right.cores)
    return coordinates * transitions


def distance(left, right):
    if left.shape != right.shape:
        raise ValueError('trains have different physical axes')
    # Identical validated chains (including encode/decode round trips) are
    # exactly equivalent by construction.
    if left == right:
        return 0.0

    dense_embeddable = _shape_product(left) <= DENSE_LIMIT
    dense_reading = None
    if dense_embeddable:
        try:
            dense_reading = _dense_distance(left, right)
        except (ValueError, OverflowError, ArithmeticError):
            # Extreme gauge scales can make a float reconstruction non-finite;
            # the chain/Decimal engines below still answer on the cores.
            dense_reading = None
        # Bitwise-equal reconstructed coordinates mean the equivalence is exact
        # in the represented floating-point tensor (e.g. exact power-of-two
        # gauge redistributions and interchange copies).
        if dense_reading == 0.0:
            return 0.0
        if _element_decimal_work(left, right) <= _DECIMAL_ELEMENT_WORK:
            return _decimal_element_distance(left, right)
        if dense_reading is not None:
            return dense_reading

    # Beyond the dense budget (or when reconstruction could not be formed):
    # stay on the chain representation.  Prefer the high-precision transfer
    # contraction when its workspace is modest.
    if _work_estimate(left, right) <= _DECIMAL_WORK_LIMIT:
        return _decimal_transfer_distance(left, right)
    return _chain_distance(left, right)
