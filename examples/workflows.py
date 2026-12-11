"""Reproducible examples for tensor-train arithmetic and contraction."""
from itertools import product
from math import hypot, isclose, isfinite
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


def _sparse_demo_problem():
    from bondloom import Observation, from_matrix

    matrix = ((2.0, 0.5, -1.0, 0.0, 1.0, 0.25),
              (0.0, 3.0, 0.5, -1.0, 0.0, 1.0),
              (1.0, 0.0, 2.0, 0.5, -1.0, 0.0),
              (0.5, 1.0, 0.0, 3.0, 0.5, -1.0),
              (-1.0, 0.5, 1.0, 0.0, 2.0, 0.5),
              (0.25, -1.0, 0.0, 1.0, 0.5, 3.0))
    operator = from_matrix(matrix, (2, 3), (2, 3), rank_cap=6).operator
    x_true = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    y_true = [sum(matrix[row][k] * x_true[k] for k in range(6)) for row in range(6)]
    coordinates = [(i, j) for i in range(2) for j in range(3)]
    weights = (1.0, 2.0, 1.5, 1.0, 3.0, 0.75)
    records = [Observation(f'r{i}', coordinate, y_true[i], weight)
               for i, (coordinate, weight) in enumerate(zip(coordinates, weights))]
    # Same output coordinates carry extra records with different weights.
    records.append(Observation('r6', (0, 0), y_true[0], 4.0))
    records.append(Observation('r7', (1, 2), y_true[5], 2.0))
    return operator, matrix, x_true, records


def sparse_observations():
    """Sharded weighted records: canonical losses, identity reads, derivatives and caps."""
    from bondloom import (FederatedAggregator, Observation, ObservationParty,
                          fit_observations, materialize)

    operator, matrix, x_true, records = _sparse_demo_problem()
    common = dict(rank_cap=2, max_iterations=400, loss_threshold=0.0, gradient_tolerance=1e-12)
    result = fit_observations(operator, records, **common)
    assert result.trusted and result.loss < 1e-12, result.stop
    values = materialize(result.train).values
    assert max(abs(a - b) for a, b in zip(values, x_true)) < 1e-6
    losses = [step.loss for step in result.steps]
    assert all(losses[i + 1] < losses[i] for i in range(len(losses) - 1))
    assert all(step.decrease > 0 for step in result.steps[1:])
    # Every raw record is represented in the verified full-batch evidence.
    assert len(result.evidences) == len(records)
    assert abs(result.verify().loss - result.loss) <= 1e-12 * max(1.0, result.loss)
    # A caller loss threshold gives an early successful stop.
    thresholded = fit_observations(operator, records, rank_cap=2, max_iterations=400,
                                  loss_threshold=1e-8, gradient_tolerance=0.0)
    assert thresholded.stop == 'loss_threshold' and thresholded.loss <= 1e-8

    # Centralized trajectory versus a three-party sharding with reversed reply order.
    shards = (records[:3], records[3:6], records[6:])
    parties = [ObservationParty(f'party-{i}', operator, shard) for i, shard in enumerate(shards)]
    distributed = FederatedAggregator(operator, parties).run(**common, reply_order=[2, 0, 1])
    ref_losses = tuple(step.loss for step in result.steps)
    got_losses = tuple(step.loss for step in distributed.steps)
    assert len(got_losses) == len(ref_losses)
    assert max(abs(a - b) for a, b in zip(got_losses, ref_losses)) <= 1e-9 * max(1.0, max(map(abs, ref_losses)))
    for record in records:
        assert abs(distributed.prediction(record.id) - result.prediction(record.id)) <= 1e-9
    for coordinate in ((0, 0), (0, 1), (1, 0), (1, 2)):
        assert abs(distributed.derivative(coordinate) - result.derivative(coordinate)) <= 1e-9
    assert distributed.stop == result.stop
    # Each party reads only its own shard's identities from the trusted result.
    for party, shard in zip(parties, shards):
        reads = party.predictions(distributed)
        assert set(reads) == {record.id for record in shard}

    # Analytic derivative agrees with central finite differences of the batch loss.
    x_hat = list(values)

    def batch_loss(x):
        total = 0.0
        for record in records:
            row = record.coordinate[0] * 3 + record.coordinate[1]
            prediction = sum(matrix[row][k] * x[k] for k in range(6))
            total += record.weight * (prediction - record.value) ** 2
        return total

    for coordinate in ((0, 0), (1, 2)):
        k = coordinate[0] * 3 + coordinate[1]
        h = 1e-5
        plus, minus = x_hat.copy(), x_hat.copy()
        plus[k] += h
        minus[k] -= h
        finite = (batch_loss(plus) - batch_loss(minus)) / (2 * h)
        analytic = result.derivative(coordinate)
        assert abs(analytic - finite) <= 1e-6, (coordinate, analytic, finite)

    # Iteration cap and time cap always return a rank-legal trusted result.
    capped = fit_observations(operator, records, rank_cap=2, max_iterations=3,
                             gradient_tolerance=0.0)
    assert capped.stop == 'iteration_limit' and len(capped.steps) == 4
    assert all(rank <= 2 for rank in capped.train.ranks)
    timed = fit_observations(operator, records, rank_cap=2, max_iterations=10000,
                             gradient_tolerance=0.0, time_limit=1e-6)
    assert timed.stop in ('time_limit', 'initial_unconfirmed')
    assert all(rank <= 2 for rank in timed.train.ranks)
    if timed.trusted:
        assert timed.loss is not None and timed.steps
    else:
        assert timed.stop == 'initial_unconfirmed' and timed.loss is None

    # Queries stay available when the full output/input exceeds the dense budget.
    from bondloom import separable_operator
    from bondloom.core import Core
    from bondloom.train import Train
    big_shape = (4, 4, 4, 4, 4, 4, 4, 4, 4)
    factors = tuple(tuple(tuple(1.0 if i == j else 0.35 * ((i + 2 * j + k) % 5) - 0.7
                                for j in range(4)) for i in range(4)) for k in range(9))
    big_operator = separable_operator(factors)
    assert 4 ** 9 > 65_536 and big_operator.train.storage < 10_000
    vectors = tuple(tuple(1.0 + 0.25 * ((k + j) % 3) for j in range(4)) for k in range(9))
    big_truth = Train(tuple(Core(1, 4, 1, vectors[k]) for k in range(9)))
    m_v = [tuple(sum(factors[k][i][j] * vectors[k][j] for j in range(4)) for i in range(4))
           for k in range(9)]

    def big_reference(coordinate):
        value = 1.0
        for k, axis in enumerate(coordinate):
            value *= m_v[k][axis]
        return value

    big_records = [Observation(f'big-{i}', tuple((i * 7 + k * 3) % 4 for k in range(9)),
                               big_reference(tuple((i * 7 + k * 3) % 4 for k in range(9))),
                               1.0 if i % 3 else 2.0) for i in range(32)]
    big_result = fit_observations(big_operator, big_records, rank_cap=1, max_iterations=30,
                                 time_limit=10.0)
    assert all(rank <= 1 for rank in big_result.train.ranks)
    query_coord = (2, 1, 3, 0, 2, 1, 3, 0, 2)
    direct = 0.0
    for evidence in big_result.evidences:
        entry = 1.0
        for k in range(9):
            entry *= factors[k][evidence.coordinate[k]][query_coord[k]]
        direct += 2.0 * evidence.weight * evidence.residual * entry
    assert abs(big_result.derivative(query_coord) - direct) <= 1e-9 * max(1.0, abs(direct))
    assert all(isfinite(value) for value in big_result.predictions)

    return {'stop': result.stop, 'loss': result.loss, 'accepted_steps': len(result.steps) - 1,
            'distributed_stop': distributed.stop, 'sharding_loss_max_diff':
            max(abs(a - b) for a, b in zip(got_losses, ref_losses)),
            'capped_stop': capped.stop, 'timed_stop': timed.stop,
            'big_stop': big_result.stop, 'big_loss': big_result.loss}

WORKFLOWS = (decomposition, hard_rank, coordinate_probes, conditioned, weighted_marginal, gram_matrix,
             arithmetic, rounded, reorder_and_read, zero_chain, output_limit)

WORKFLOWS += (matrix_pairing, operator_composition, adjoint_identity, compressed_inverse,
              sparse_observations,)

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
