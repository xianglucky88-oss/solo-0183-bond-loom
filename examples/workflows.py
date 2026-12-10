"""Reproducible examples for tensor-train arithmetic and contraction."""
from itertools import product
from math import hypot, isclose
from bondloom import (Dense, audit, axis_gram, combine, compress, condition, decode, distance, encode,
                      inner, left_normalize, marginal, materialize, norm, permute, probe, product_train,
                      rank_profile, read_block, round_train, value_at)


def field():
    points = product(range(2), range(3), range(4))
    return Dense((2, 3, 4), tuple((i + 1) * (2 + k) - (1 + j) * (k - i) for i, j, k in points))


def close_values(expected, actual):
    assert all(isclose(a, b, abs_tol=2e-10, rel_tol=1e-10) for a, b in zip(expected, actual, strict=True))


def decomposition():
    """Reconstruct a rectangular field and report cut and residual evidence."""
    tensor = field()
    fit = compress(tensor)
    close_values(tensor.values, materialize(fit.train).values)
    result = audit(tensor, fit)
    assert result['measured_error'] < 1e-10 and max(result['left_orthogonality']) < 1e-12
    return result


def hard_rank():
    """Expose rank-cap failure against a requested relative truncation target."""
    result = rank_profile(field(), (1, 4), 1e-10)
    assert not result[0][1] and result[1][1]
    assert abs(result[0][2]['discarded_norm'] - result[0][2]['measured_error']) < 1e-9
    return result


def coordinate_probes():
    """Reuse both leading contractions and repeated full coordinates."""
    tensor = field()
    train = compress(tensor).train
    points = ((1, 2, 0), (1, 2, 3), (1, 2, 0), (0, 1, 1))
    result = probe(train, points)
    close_values((tensor[p] for p in points), result)
    assert isclose(value_at(train, points[0]), result[0])
    return result


def conditioned():
    """Condition a middle and trailing axis without materializing the full chain."""
    tensor = field()
    train = compress(tensor).train
    remaining = condition(train, {1: 1, 2: 3})
    assert remaining.shape == (2,)
    close_values((tensor[i, 1, 3] for i in range(2)), materialize(remaining).values)
    assert isclose(condition(train, {0: 1, 1: 2, 2: 3}), tensor[1, 2, 3])
    return materialize(remaining).values


def weighted_marginal():
    """Contract signed weights across two selected axes."""
    tensor = field()
    trained = compress(tensor).train
    weights = (1, -2, 3)
    result = marginal(trained, {1: weights, 0: (1, -1)})
    close_values((sum(w * (tensor[0, j, k] - tensor[1, j, k]) for j, w in enumerate(weights))
                  for k in range(4)), materialize(result).values)
    return materialize(result)


def gram_matrix():
    """Compare contracted Gram entries against dense physical-axis dot products."""
    tensor = field()
    observed = axis_gram(compress(tensor).train, 1)
    for j in range(3):
        row = (sum(tensor[i, j, k] * tensor[i, q, k] for i in range(2) for k in range(4))
               for q in range(3))
        close_values(row, observed[j])
    return observed


def arithmetic():
    """Construct exact block addition and pointwise products in train form."""
    tensor = field()
    base = compress(tensor).train
    squared = product_train(base, base)
    result = combine(squared, base, -2)
    close_values((x * x - 2 * x for x in tensor.values), materialize(result).values)
    assert isclose(inner(base, base), sum(x * x for x in tensor.values), rel_tol=1e-12)
    return result.ranks, norm(base)


def rounded():
    """Canonicalize and recompress an enlarged chain after exact arithmetic."""
    tensor = field()
    base = compress(tensor).train
    enlarged = combine(base, base, 2)
    canonical = left_normalize(enlarged)
    result = round_train(canonical, tolerance=1e-10, rank_cap=4)
    close_values((3 * x for x in tensor.values), materialize(result.train).values)
    assert result.target_met and result.train.storage <= enlarged.storage
    assert distance(base, decode(encode(base))) < 1e-5
    return enlarged.ranks, result.train.ranks, result.budget_used


def reorder_and_read():
    """Preserve row-major identity through axis permutation and bounded block reads."""
    original = field()
    ordered = permute(original, (2, 0, 1))
    train = compress(ordered).train
    block = read_block(train, ((1, 3), (0, 2), (1, 3)))
    close_values((original[i, j, k] for k, i, j in product(range(1, 3), range(2), range(1, 3))), block.values)
    return block


def zero_chain():
    """Keep a valid boundary rank for a tensor with no singular energy."""
    zeros = Dense((2, 3, 4), (0,) * 24)
    result = compress(zeros, rank_cap=2)
    assert materialize(result.train) == zeros and norm(result.train) == 0
    return result.train.ranks


def output_limit():
    """Reject oversized reconstruction before the dense block is assembled."""
    train = compress(field()).train
    try:
        read_block(train, ((0, 2), (0, 3), (0, 4)), limit=3)
    except ValueError as error:
        return str(error)
    raise AssertionError('ignored reconstruction limit')



def _operator_pair():
    from bondloom import separable_operator

    outer = separable_operator((((1, 2), (3, -1)), ((1,), (2,))))
    inner = separable_operator((((2,), (1,)), ((3, 4),)))
    return outer, inner


def matrix_pairing():
    from bondloom import from_matrix, to_matrix

    matrix = ((1, 2), (3, 4), (5, 6), (7, 8))
    operator = from_matrix(matrix, (2, 2), (2, 1)).operator
    observed = to_matrix(operator)
    assert max(abs(a - b) for x, y in zip(matrix, observed) for a, b in zip(x, y)) < 1e-10
    return operator.input_shape, operator.output_shape, operator.ranks


def operator_composition():
    from bondloom import Dense, apply_operator, compose_operators, compress, materialize

    outer, inner = _operator_pair()
    vector = compress(Dense((1, 2), (2, -1))).train
    composed = materialize(apply_operator(compose_operators(outer, inner), vector)).values
    assert max(abs(a - b) for a, b in zip(composed, (8, 16, 10, 20))) < 1e-10
    return composed


def adjoint_identity():
    from bondloom import Dense, adjoint, apply_operator, compress, inner

    operator, _ = _operator_pair()
    x = compress(Dense((2, 1), (3, 2))).train
    y = compress(Dense((2, 2), (1, 2, 1, -2))).train
    left, right = inner(apply_operator(operator, x), y), inner(x, apply_operator(adjoint(operator), y))
    assert abs(left - right) < 1e-10
    return left, right


def compressed_inverse():
    from bondloom import Dense, compress, materialize, separable_operator, solve_least_squares

    operator = separable_operator((((0, 2), (2, 0)), ((1, 0), (0, -1))))
    rhs = compress(Dense((2, 2), (6, -8, 2, -4))).train
    result = solve_least_squares(operator, rhs, rank_cap=2)
    values = materialize(result.train).values
    assert max(abs(a - b) for a, b in zip(values, (1, 2, 3, 4))) < 1e-9
    return result.stop, result.steps[-1].residual, values

WORKFLOWS = (decomposition, hard_rank, coordinate_probes, conditioned, weighted_marginal, gram_matrix,
             arithmetic, rounded, reorder_and_read, zero_chain, output_limit)

WORKFLOWS += (matrix_pairing, operator_composition, adjoint_identity, compressed_inverse,)

def main():
    from argparse import ArgumentParser
    choices = {workflow.__name__.replace('_', '-'): workflow for workflow in WORKFLOWS}
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('workflow', choices=(*choices, 'all'), default='all', nargs='?')
    selected = parser.parse_args().workflow
    cases = choices if selected == 'all' else {selected: choices[selected]}
    for label, run in cases.items():
        print(label, run())


if __name__ == '__main__':
    main()
