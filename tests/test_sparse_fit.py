"""Contract tests for sparse weighted observation fitting and the party protocol.

Run from the repository root with:

    python3 -m unittest tests.test_sparse_fit -v
    python3 tests/test_sparse_fit.py
"""
import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bondloom import (  # noqa: E402
    Dense, FederatedAggregator, Observation, ObservationParty, compress,
    fit_observations, from_matrix, materialize, run_federated_fit,
    separable_operator,
)
from bondloom.core import Core  # noqa: E402
from bondloom.train import Train  # noqa: E402

COORDINATES = [(i, j) for i in range(2) for j in range(3)]
WEIGHTS = (1.0, 2.0, 1.5, 1.0, 3.0, 0.75)
MATRIX = (
    (2.0, 0.5, -1.0, 0.0, 1.0, 0.25),
    (0.0, 3.0, 0.5, -1.0, 0.0, 1.0),
    (1.0, 0.0, 2.0, 0.5, -1.0, 0.0),
    (0.5, 1.0, 0.0, 3.0, 0.5, -1.0),
    (-1.0, 0.5, 1.0, 0.0, 2.0, 0.5),
    (0.25, -1.0, 0.0, 1.0, 0.5, 3.0),
)
X_TRUE = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)


def build_problem():
    operator = from_matrix(MATRIX, (2, 3), (2, 3), rank_cap=6).operator
    y_true = [sum(MATRIX[row][k] * X_TRUE[k] for k in range(6)) for row in range(6)]
    records = [Observation(f'r{i}', coordinate, y, weight)
               for i, (coordinate, y, weight)
               in enumerate(zip(COORDINATES, y_true, WEIGHTS))]
    # Duplicate output coordinates with extra (differently weighted) records.
    records.append(Observation('r6', (0, 0), y_true[0], 4.0))
    records.append(Observation('r7', (1, 2), y_true[5], 2.0))
    return operator, records


def dense_batch_loss(x, records):
    total = 0.0
    for record in records:
        row = record.coordinate[0] * 3 + record.coordinate[1]
        prediction = sum(MATRIX[row][k] * x[k] for k in range(6))
        total += record.weight * (prediction - record.value) ** 2
    return total


COMMON = dict(rank_cap=2, max_iterations=220, loss_threshold=0.0,
              gradient_tolerance=1e-12)


class SparseFitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.operator, cls.records = build_problem()

    def test_record_validation(self):
        with self.assertRaises(ValueError):
            Observation('bad-weight', (0, 0), 1.0, -0.1)
        with self.assertRaises(ValueError):
            Observation('bad-coord-type', (0.0, 0), 1.0)
        # Coordinate ranges are validated against the operator axes.
        with self.assertRaises((ValueError, IndexError)):
            fit_observations(self.operator, [Observation('x', (9, 9), 1.0)])
        with self.assertRaises(ValueError):
            fit_observations(self.operator, [])
        with self.assertRaises(ValueError):
            fit_observations(self.operator,
                              [Observation('dup', (0, 0), 1.0),
                               Observation('dup', (0, 1), 2.0)])
        with self.assertRaises(ValueError):
            fit_observations(self.operator, self.records, rank_cap=0)
        with self.assertRaises(ValueError):
            fit_observations(self.operator, self.records, max_iterations=-1)

    def test_exact_recovery_loss_and_derivative(self):
        result = fit_observations(self.operator, self.records, **COMMON)
        self.assertTrue(result.trusted)
        self.assertLess(result.loss, 1e-12)
        self.assertIn(result.stop, ('gradient_tolerance', 'no_descent_after_rounding',
                                    'loss_threshold'))
        values = materialize(result.train).values
        self.assertLess(max(abs(a - b) for a, b in zip(values, X_TRUE)), 1e-6)
        losses = [step.loss for step in result.steps]
        self.assertTrue(all(losses[i + 1] < losses[i] for i in range(len(losses) - 1)))
        self.assertTrue(all(step.decrease > 0 for step in result.steps[1:]))
        # The reported full-batch loss is independently recomputable from raw records.
        self.assertAlmostEqual(result.verify().loss, result.loss, delta=1e-12 * max(1, result.loss))
        # Identity-based reads.
        by_id = result.predictions_by_id()
        self.assertEqual(set(by_id), {r.id for r in self.records})
        for record in self.records:
            self.assertAlmostEqual(result.prediction(record.id), by_id[record.id], places=12)
        with self.assertRaises(KeyError):
            result.prediction('missing')
        # Derivative vs central finite differences of the same full-batch loss.
        x_hat = list(values)
        for coordinate in ((0, 0), (0, 2), (1, 0), (1, 2)):
            k = coordinate[0] * 3 + coordinate[1]
            h = 1e-5
            plus, minus = x_hat.copy(), x_hat.copy()
            plus[k] += h
            minus[k] -= h
            fd = (dense_batch_loss(plus, self.records) - dense_batch_loss(minus, self.records)) / (2 * h)
            analytic = result.derivative(coordinate)
            tol = max(1e-9, 1e-9 * max(abs(analytic), abs(fd))) + 1e-7
            self.assertLess(abs(analytic - fd), tol, (coordinate, analytic, fd))

    def test_threshold_early_success(self):
        result = fit_observations(self.operator, self.records, rank_cap=2,
                                 max_iterations=300, loss_threshold=1e-6,
                                 gradient_tolerance=0.0)
        self.assertEqual(result.stop, 'loss_threshold')
        self.assertTrue(result.success)
        self.assertLessEqual(result.loss, 1e-6)

    def test_iteration_limit_returns_last_trusted(self):
        result = fit_observations(self.operator, self.records, rank_cap=2,
                                 max_iterations=3, gradient_tolerance=0.0)
        self.assertEqual(result.stop, 'iteration_limit')
        self.assertEqual(len(result.steps), 4)
        self.assertEqual([step.index for step in result.steps], [0, 1, 2, 3])
        self.assertTrue(all(rank <= 2 for rank in result.train.ranks))
        self.assertEqual(result.loss, result.steps[-1].loss)

    def test_rank_cap_legality(self):
        result = fit_observations(self.operator, self.records, rank_cap=1,
                                 max_iterations=40, gradient_tolerance=0.0)
        self.assertTrue(result.trusted)
        self.assertTrue(all(rank <= 1 for rank in result.train.ranks))
        self.assertGreater(result.loss, 1e-6)

    def test_time_limit_zero_is_explicit(self):
        result = fit_observations(self.operator, self.records, rank_cap=2,
                                 max_iterations=100, time_limit=0.0)
        self.assertIn(result.stop, ('time_limit', 'initial_unconfirmed'))
        self.assertTrue(all(rank <= 2 for rank in result.train.ranks))
        if result.stop == 'initial_unconfirmed':
            self.assertFalse(result.trusted)
            self.assertIsNone(result.loss)
            self.assertEqual(result.steps, ())
        else:
            self.assertTrue(result.trusted)
            self.assertIsNotNone(result.loss)

    def test_fake_clock_deadline_returns_time_limit(self):
        calls = {'n': 0}

        def clock():
            calls['n'] += 1
            return 1000.0 + 0.001 * calls['n']

        result = fit_observations(self.operator, self.records, rank_cap=2,
                                 max_iterations=10000, gradient_tolerance=0.0,
                                 time_limit=0.05, clock=clock)
        self.assertEqual(result.stop, 'time_limit')
        self.assertTrue(result.trusted)
        self.assertGreaterEqual(len(result.steps), 1)
        self.assertTrue(all(rank <= 2 for rank in result.train.ranks))

    def test_sharding_and_reply_order_invariance(self):
        ref = fit_observations(self.operator, self.records, **COMMON)
        ref_losses = [s.loss for s in ref.steps]
        coords = [(0, 0), (0, 1), (1, 0), (1, 2)]
        ref_deriv = [ref.derivative(c) for c in coords]
        ids = [r.id for r in self.records]

        def assert_aligns(result, label):
            self.assertEqual(result.stop, ref.stop, label)
            losses = [s.loss for s in result.steps]
            self.assertEqual(len(losses), len(ref_losses), label)
            tol = max(1e-9, 1e-9 * max(abs(v) for v in ref_losses))
            self.assertLessEqual(max(abs(a - b) for a, b in zip(losses, ref_losses)), tol, label)
            pred_tol = max(1e-9, 1e-9 * max(abs(ref.prediction(i)) for i in ids))
            self.assertLessEqual(max(abs(result.prediction(i) - ref.prediction(i)) for i in ids),
                                 pred_tol, label)
            d_tol = max(1e-9, 1e-9 * max(abs(v) for v in ref_deriv))
            self.assertLessEqual(max(abs(result.derivative(c) - d)
                                     for c, d in zip(coords, ref_deriv)), d_tol, label)

        # Three balanced shards, default canonical party order.
        shards = [self.records[:3], self.records[3:6], self.records[6:]]
        parties = [ObservationParty(f'A{i}', self.operator, shard)
                   for i, shard in enumerate(shards)]
        agg = FederatedAggregator(self.operator, parties)
        assert_aligns(agg.run(**COMMON), 'three-shard')

        # Different partition and reversed integer reply order.
        shards_b = [self.records[0:1] + self.records[4:5] + self.records[7:8],
                    self.records[1:2] + self.records[3:4] + self.records[5:6],
                    self.records[2:3] + self.records[6:7]]
        parties_b = [ObservationParty(f'B{i}', self.operator, shard)
                     for i, shard in enumerate(shards_b)]
        agg_b = FederatedAggregator(self.operator, parties_b)
        assert_aligns(agg_b.run(**COMMON, reply_order=[2, 0, 1]), 'reordered-shards')

        # One party via the convenience entry.
        single = run_federated_fit(self.operator, [self.records], party_ids=['sole'], **COMMON)
        assert_aligns(single, 'single-party')

        # Eight singleton shards with shuffled reply order and party-id tokens.
        singleton = [[r] for r in self.records]
        parties_d = [ObservationParty(f'P{r.id}', self.operator, [r]) for r in self.records]
        order = list(range(len(parties_d)))
        random.Random(2024).shuffle(order)
        many = FederatedAggregator(self.operator, parties_d).run(**COMMON, reply_order=order)
        assert_aligns(many, 'singleton-shuffled')

        # Parties can read their own identities from the final trusted result.
        for party, shard in zip(parties, shards):
            reads = party.predictions(ref)
            self.assertEqual(set(reads), {r.id for r in shard})
            for record in shard:
                self.assertAlmostEqual(reads[record.id], ref.prediction(record.id), places=12)
        # Derivative query through aggregated party contributions matches direct.
        agg_deriv = agg.query_derivative(ref, (1, 2), reply_order=[1, 2, 0])
        self.assertAlmostEqual(agg_deriv, ref.derivative((1, 2)), delta=1e-12)

    def test_same_explicit_initial_point_is_invariant(self):
        initial = compress(Dense((2, 3), (0.2, -0.3, 0.4, -0.5, 0.6, -0.7)),
                           tolerance=0.0, rank_cap=2, relative=False).train
        a = fit_observations(self.operator, self.records, initial=initial, **COMMON)
        shards = [self.records[:4], self.records[4:]]
        b = run_federated_fit(self.operator, shards, initial=initial, **COMMON)
        self.assertEqual([s.loss for s in a.steps], [s.loss for s in b.steps])
        self.assertEqual(a.stop, b.stop)

    def test_record_coercion_forms(self):
        # Tuple form (id, coordinate, reading, weight) and dict aliases.
        tuples = [(f't{i}', c, y, w) for i, (c, y, w)
                  in enumerate(zip(COORDINATES,
                                   [sum(MATRIX[r][k] * X_TRUE[k] for k in range(6))
                                    for r in range(6)], WEIGHTS))]
        result = fit_observations(self.operator, tuples, rank_cap=2, max_iterations=120,
                                  gradient_tolerance=1e-12)
        self.assertTrue(result.trusted)
        self.assertEqual(set(result.predictions_by_id()), {f't{i}' for i in range(6)})
        dicts = [{'identity': 'd0', 'point': (0, 0), 'reading': tuples[0][2], 'w': 1.0},
                 {'record_id': 'd1', 'output_coordinate': (0, 1), 'target': tuples[1][2],
                  'weight': 2.0}]
        result_d = fit_observations(self.operator, dicts, rank_cap=2, max_iterations=60)
        self.assertEqual(set(result_d.predictions_by_id()), {'d0', 'd1'})
        # (coordinate, reading, weight) without id gets a generated identity.
        short = [((0, 0), tuples[0][2], 1.0)]
        result_s = fit_observations(self.operator, short, rank_cap=2, max_iterations=10)
        self.assertTrue(any(str(rid).startswith('__record_') for rid in result_s.predictions_by_id()))

    def test_integer_party_ids_and_id_reply_order(self):
        shards = [self.records[:4], self.records[4:]]
        parties = [ObservationParty(0, self.operator, shards[0]),
                   ObservationParty(1, self.operator, shards[1])]
        aggregator = FederatedAggregator(self.operator, parties)
        # Reply order expressed as party identity tokens (here ids are ints).
        result = aggregator.run(rank_cap=2, max_iterations=60,
                               gradient_tolerance=1e-12, reply_order=[1, 0])
        ref = run_federated_fit(self.operator, shards, party_ids=[0, 1],
                                rank_cap=2, max_iterations=60, gradient_tolerance=1e-12)
        self.assertEqual([s.loss for s in result.steps], [s.loss for s in ref.steps])
        self.assertEqual(result.stop, ref.stop)

    def test_unexpandable_shape_queries_remain_available(self):
        shape = (4, 4, 4, 4, 4, 4, 4, 4, 4)  # 4^9 = 262144 > Dense limit 65536
        factors = tuple(
            tuple(tuple(1.0 if i == j else 0.35 * ((i + 2 * j + k) % 5) - 0.7
                        for j in range(4)) for i in range(4))
            for k in range(9))
        operator = separable_operator(factors)
        self.assertGreater(math.prod(shape), 65536)
        self.assertLess(operator.train.storage, 10_000)
        vectors = tuple(tuple(1.0 + 0.25 * ((k + j) % 3) for j in range(4))
                        for k in range(9))
        m_v = [tuple(sum(factors[k][i][j] * vectors[k][j] for j in range(4))
                      for i in range(4)) for k in range(9)]

        def reference(coordinate):
            value = 1.0
            for k, axis in enumerate(coordinate):
                value *= m_v[k][axis]
            return value

        rng = random.Random(7)
        coords = [tuple(rng.randrange(4) for _ in range(9)) for _ in range(16)]
        records = [Observation(f'big-{i}', coordinate, reference(coordinate),
                               1.0 if i % 3 else 2.0) for i, coordinate in enumerate(coords)]
        result = fit_observations(operator, records, rank_cap=1, max_iterations=8,
                                 gradient_tolerance=0.0, time_limit=15.0)
        self.assertTrue(result.trusted)
        self.assertTrue(all(rank <= 1 for rank in result.train.ranks))
        self.assertTrue(all(math.isfinite(v) for v in result.predictions))
        query = (2, 1, 3, 0, 2, 1, 3, 0, 2)
        direct = 0.0
        for evidence in result.evidences:
            entry = 1.0
            for k in range(9):
                entry *= factors[k][evidence.coordinate[k]][query[k]]
            direct += 2.0 * evidence.weight * evidence.residual * entry
        analytic = result.derivative(query)
        self.assertLessEqual(abs(analytic - direct),
                             max(1e-9, 1e-9 * abs(direct)))
        party = ObservationParty('big-party', operator, records[:8])
        reads = party.predictions(result)
        self.assertEqual(set(reads), {r.id for r in records[:8]})


if __name__ == '__main__':
    unittest.main(verbosity=2)
