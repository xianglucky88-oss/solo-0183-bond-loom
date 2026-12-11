"""Spec acceptance checks for the sparse distributed fitting feature."""
import math
import sys
import time

sys.path.insert(0, '/workspace')

from bondloom import (
    Observation, fit_observations, ObservationParty, FederatedAggregator,
    run_federated_fit, from_matrix, Dense, compress, materialize,
    separable_operator, FitResult,
)
from bondloom.observations import derivative_at, evaluate_records, normalize_observations
from bondloom.fitting import FitStep

FAILURES = []


def check(cond, label, detail=''):
    if cond:
        print(f'  PASS {label}')
    else:
        FAILURES.append((label, detail))
        print(f'  FAIL {label} {detail}')


def maxdiff(a, b):
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def make_problem(seed=0, n_coord=(2, 3), cap=2, noisy=False, n_extra=2):
    """Deterministic small identifiable problem with a known rank-cap X*."""
    M = (
        (2.0, 0.5, -1.0, 0.0, 1.0, 0.25),
        (0.0, 3.0, 0.5, -1.0, 0.0, 1.0),
        (1.0, 0.0, 2.0, 0.5, -1.0, 0.0),
        (0.5, 1.0, 0.0, 3.0, 0.5, -1.0),
        (-1.0, 0.5, 1.0, 0.0, 2.0, 0.5),
        (0.25, -1.0, 0.0, 1.0, 0.5, 3.0),
    )
    op = from_matrix(M, (2, 3), (2, 3), rank_cap=6).operator
    xtrue = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    ytrue = [sum(M[r][k] * xtrue[k] for k in range(6)) for r in range(6)]
    coords = [(i, j) for i in range(2) for j in range(3)]
    weights = [1.0, 2.0, 1.5, 1.0, 3.0, 0.75]
    recs = []
    for i, (c, y, w) in enumerate(zip(coords, ytrue, weights)):
        recs.append(Observation(f'r{i}', c, y, w))
    k = 6
    for extra in range(n_extra):
        c = coords[extra % len(coords)]
        row = c[0] * 3 + c[1]
        y = ytrue[row] + (0.002 * (extra + 1) if noisy else 0.0)
        recs.append(Observation(f'r{k}', c, y, 1.0 + extra)); k += 1
    return op, M, xtrue, ytrue, recs


def trajectory_signature(res):
    return (tuple(s.loss for s in res.steps),
            tuple(res.predictions_by_id()[rid] for rid in sorted(res.predictions_by_id(), key=str)),
            tuple(res.derivative(c) for c in [(0, 0), (0, 1), (1, 0), (1, 2)]),
            res.stop, res.trusted, res.loss)


print('== 1. exact identifiable task reaches threshold and recovers X ==')
op, M, xtrue, ytrue, recs_clean = make_problem(noisy=False, n_extra=2)
COMMON = dict(rank_cap=2, max_iterations=400, loss_threshold=0.0, gradient_tolerance=1e-12)
t0 = time.monotonic()
res = fit_observations(op, recs_clean, **COMMON)
print('  stop=', res.stop, 'loss=', res.loss, 'steps=', len(res.steps), 'time=%.3f' % (time.monotonic() - t0))
Xhat = materialize(res.train).values
check(res.trusted, 'trusted result')
check(res.stop in ('gradient_tolerance', 'no_descent_after_rounding', 'loss_threshold'),
      'converged terminal stop', res.stop)
check(res.loss < 1e-12, 'machine-precision loss for consistent data', f'{res.loss:.3e}')
check(maxdiff(Xhat, xtrue) < 1e-6, 'recover known X*', f'maxerr={maxdiff(Xhat, xtrue):.3e}')
# explicit caller threshold yields early successful stop
res_th = fit_observations(op, recs_clean, rank_cap=2, max_iterations=400,
                         loss_threshold=1e-8, gradient_tolerance=0.0)
check(res_th.stop == 'loss_threshold' and res_th.success and res_th.loss <= 1e-8,
      'tight caller threshold gives early success', f'{res_th.stop} L={res_th.loss:.3e}')
# every accepted step strictly decreases
losses = [s.loss for s in res.steps]
check(all(losses[i + 1] < losses[i] for i in range(len(losses) - 1)), 'strict per-step loss descent')
check(all(s.decrease > 0 for s in res.steps[1:]), 'positive recorded decreases')
# independently recompute final loss from raw records via a fresh evaluation
ev = res.verify()
check(abs(ev.loss - res.loss) <= 1e-12 * max(1.0, abs(res.loss)), 'reported loss matches independent re-evaluation')
# per-id predictions match readings for consistent data
preds = res.predictions_by_id()
check(all(abs(preds[r.id] - r.value) < 1e-7 for r in recs_clean), 'identity predictions match readings')
# derivative vs central finite differences of the SAME full-batch loss
def dense_loss(x, records=recs_clean):
    tot = 0.0
    for r in records:
        row = r.coordinate[0] * 3 + r.coordinate[1]
        p = sum(M[row][k] * x[k] for k in range(6))
        tot += r.weight * (p - r.value) ** 2
    return tot

xvec = list(Xhat)
fd_ok = True
for coord in [(0, 0), (1, 0), (1, 2)]:
    k = coord[0] * 3 + coord[1]
    h = 1e-5
    xp = xvec.copy(); xp[k] += h
    xm = xvec.copy(); xm[k] -= h
    fd = (dense_loss(xp) - dense_loss(xm)) / (2 * h)
    an = res.derivative(coord)
    tol = max(1e-9, 1e-9 * max(abs(an), abs(fd))) + 1e-7
    if abs(an - fd) > tol:
        fd_ok = False
        print('   FD mismatch', coord, an, fd, abs(an - fd))
check(fd_ok, 'analytic derivative matches finite differences within spec tol')
# derivative via federated contribution sum agrees
agg = FederatedAggregator(op, [ObservationParty('p0', op, recs_clean)])
gfed = agg.query_derivative(res, (1, 2))
check(abs(gfed - res.derivative((1, 2))) < 1e-12, 'aggregator derivative contributions sum to result derivative',
      f'{gfed} vs {res.derivative((1,2))}')

print('== 2. sharding / reply-order invariance (spec tolerance) ==')
ids = [r.id for r in recs_clean]
shards_a = [recs_clean[:3], recs_clean[3:6], recs_clean[6:]]
shards_b = [recs_clean[0:1] + recs_clean[4:5] + recs_clean[7:8],
            recs_clean[1:2] + recs_clean[3:4] + recs_clean[5:6] + recs_clean[8:9],
            recs_clean[2:3] + recs_clean[6:7]]
sig_center = trajectory_signature(res)
runs = {}
# run A: three parties, default sorted reply order
parties_a = [ObservationParty(f'A{i}', op, sh) for i, sh in enumerate(shards_a)]
agg_a = FederatedAggregator(op, parties_a)
ra = agg_a.run(**COMMON)
runs['shard3-default'] = ra
# run B: different partition, reply order reversed by party id tokens
parties_b = [ObservationParty(f'B{i}', op, sh) for i, sh in enumerate(shards_b)]
agg_b = FederatedAggregator(op, parties_b)
rb = agg_b.run(**COMMON, reply_order=[2, 0, 1])
runs['shard3-reversed-reply'] = rb
# run C: all records in ONE party but reply order as id list
rc = run_federated_fit(op, [recs_clean], party_ids=['sole'], **COMMON)
runs['single-party'] = rc
# run D: eight tiny shards, shuffled reply order using party ids
import random
rng = random.Random(1234)
tiny = [[r] for r in recs_clean]
parties_d = [ObservationParty(f'P{r.id}', op, [r]) for r in recs_clean]
order_d = list(range(len(parties_d))); rng.shuffle(order_d)
rd = FederatedAggregator(op, parties_d).run(**COMMON, reply_order=order_d)
runs['many-shards-shuffled'] = rd

ref_losses = [s.loss for s in res.steps]
for name, r in runs.items():
    same_stop = r.stop == res.stop
    L = [s.loss for s in r.steps]
    n = min(len(L), len(ref_losses))
    loss_err = max(abs(a - b) for a, b in zip(L[:n], ref_losses[:n])) if n else float('inf')
    loss_tol = max(1e-9, 1e-9 * max(abs(v) for v in ref_losses[:n]))
    pred_err = max(abs(r.prediction(rid) - res.prediction(rid)) for rid in ids)
    deriv_err = max(abs(r.derivative(c) - res.derivative(c))
                    for c in [(0, 0), (0, 1), (1, 0), (1, 2)])
    check(same_stop and len(L) == len(ref_losses), f'{name}: same stop/step count',
          f'{r.stop} vs {res.stop}, {len(L)} vs {len(ref_losses)}')
    check(loss_err <= loss_tol, f'{name}: aligned accepted losses within 1e-9 rule',
          f'maxerr={loss_err:.3e} tol={loss_tol:.3e}')
    check(pred_err <= max(1e-9, 1e-9 * max(abs(res.prediction(rid)) for rid in ids)),
          f'{name}: identity predictions align', f'maxerr={pred_err:.3e}')
    check(deriv_err <= max(1e-9, 1e-9 * max(abs(res.derivative(c)) for c in [(0,0),(0,1),(1,0),(1,2)])),
          f'{name}: specified derivatives align', f'maxerr={deriv_err:.3e}')
    # each party can read its own shard predictions by original identity
    for p in (parties_a if name == 'shard3-default' else parties_b if name.startswith('shard3-rev')
              else parties_d if name == 'many-shards-shuffled' else [ObservationParty('sole', op, recs_clean)]):
        pm = p.predictions(r)
        check(set(pm) == set(p.ids) and all(abs(pm[i] - r.prediction(i)) < 1e-12 for i in p.ids),
              f'{name}: party {p.party_id} reads own identities')

print('== 3. rank cap is enforced on the returned final tensor ==')
res_cap1 = fit_observations(op, recs_clean, rank_cap=1, max_iterations=60,
                           loss_threshold=0.0, gradient_tolerance=0.0)
check(all(rk <= 1 for rk in res_cap1.train.ranks), 'cap=1 result ranks legal', str(res_cap1.train.ranks))
check(res_cap1.trusted and res_cap1.loss is not None, 'cap run returns trusted loss')
cl = [s.loss for s in res_cap1.steps]
check(all(cl[i+1] < cl[i] for i in range(len(cl)-1)), 'cap run still has strictly decreasing accepted losses')
check(res_cap1.stop in ('iteration_limit', 'no_descent_after_rounding', 'gradient_tolerance', 'loss_threshold'),
      'cap run reports a defined stop reason', res_cap1.stop)
check(res_cap1.loss > res.loss, 'rank-1 cap cannot fit rank-2 truth as well', f'{res_cap1.loss:.3e} > {res.loss:.3e}')

print('== 4. iteration upper bound ==')
res_it = fit_observations(op, recs_clean, rank_cap=2, max_iterations=3,
                          loss_threshold=0.0, gradient_tolerance=0.0)
check(res_it.stop == 'iteration_limit', 'stop reason iteration_limit', res_it.stop)
check(len(res_it.steps) == 4, 'initial + 3 accepted updates recorded', str(len(res_it.steps)))
check(all(s.index == i for i, s in enumerate(res_it.steps)), 'step indices aligned')
check(all(rk <= 2 for rk in res_it.train.ranks), 'iteration-capped result rank-legal')
check(res_it.loss == res_it.steps[-1].loss, 'result loss equals last step loss')

print('== 5. time limits ==')
# deterministic fake clock advancing 2ms per call to force a mid-run deadline
class FakeClock:
    def __init__(self, step=0.001): self.t = 1000.0; self.calls = 0; self.step = step
    def __call__(self):
        self.calls += 1
        return self.t + self.step * self.calls
fc = FakeClock(step=0.001)
res_t = fit_observations(op, recs_clean, rank_cap=2, max_iterations=10000,
                          loss_threshold=0.0, gradient_tolerance=0.0,
                          time_limit=0.05, clock=fc)
check(res_t.stop == 'time_limit', 'fake-clock deadline yields time_limit', res_t.stop)
check(res_t.trusted and res_t.loss is not None and len(res_t.steps) >= 1,
      'deadline returns last trusted result with confirmed loss')
check(len(res_t.steps) >= 2, 'deadline interrupted after at least one accepted update',
      f'steps={len(res_t.steps)}')
check(res_t.train.ranks[-1] <= 2 and all(r <= 2 for r in res_t.train.ranks), 'timeout result rank-legal')
check(res_t.loss == res_t.steps[-1].loss, 'timeout loss is the last trusted step')
# real tiny limit / zero limit -> must return explicitly, never raise
for tl in (0.0, 1e-9):
    r = fit_observations(op, recs_clean, rank_cap=2, max_iterations=100, time_limit=tl)
    check(r.stop in ('time_limit', 'initial_unconfirmed'), f'tiny time_limit={tl} graceful stop', r.stop)
    check(all(rk <= 2 for rk in r.train.ranks), 'tiny-limit result rank-legal')
    if r.stop == 'initial_unconfirmed':
        check((not r.trusted) and r.loss is None and r.steps == (), 'initial unconfirmed explicitly flagged')
    else:
        check(r.trusted and r.loss is not None, 'time-limit after initial confirmation trusted')

print('== 6. threshold early success with a loose threshold ==')
res_th = fit_observations(op, recs_clean, rank_cap=2, max_iterations=500,
                          loss_threshold=100.0, gradient_tolerance=0.0)
check(res_th.stop == 'loss_threshold' and res_th.success, 'loose threshold early success', res_th.stop)
check(res_th.loss <= 100.0, 'loss below threshold', str(res_th.loss))

print('== 7. unexpandable shapes still support prediction and derivative ==')
big_shape = (4, 4, 4, 4, 4, 4, 4, 4, 4)  # 4^9 = 262144 > DENSE_LIMIT
factors = []
for k in range(9):
    # invertible-ish 4x4 local matrices with deterministic entries
    factors.append(tuple(tuple(1.0 if i == j else (0.35 * ((i + 2 * j + k) % 5) - 0.7)
                               for j in range(4)) for i in range(4)))
big_op = separable_operator(factors)
check(big_op.output_shape == big_shape and big_op.ranks == (1,) * 10, 'big separable operator compact',
      str(big_op.ranks))
# known rank-1 input tensor X* = outer product of vectors v_k
vecs = []
for k in range(9):
    vecs.append(tuple(1.0 + 0.25 * ((k + j) % 3) for j in range(4)))
# build rank-1 train manually
from bondloom.core import Core
from bondloom.train import Train
xstar_cores = tuple(Core(1, 4, 1, vecs[k]) for k in range(9))
xstar = Train(xstar_cores)
# reference predictions via explicit product formula: (A X*)[c] = prod_k (M_k v_k)[c_k]
Mv = [tuple(sum(factors[k][i][j] * vecs[k][j] for j in range(4)) for i in range(4)) for k in range(9)]
def big_ref_pred(coord):
    p = 1.0
    for k, c in enumerate(coord):
        p *= Mv[k][c]
    return p
big_recs = []
import itertools
rng2 = random.Random(7)
coords_big = [tuple(rng2.randrange(4) for _ in range(9)) for _ in range(48)]
seen = set()
for i, c in enumerate(coords_big):
    big_recs.append(Observation(f'b{i}', c, big_ref_pred(c), 1.0 if i % 3 else 2.0))
# duplicate coordinate record
big_recs.append(Observation('b-dup', coords_big[0], big_ref_pred(coords_big[0]), 3.0))
# fit a modest number of iterations; queries must work regardless of convergence
t0 = time.monotonic()
res_big = fit_observations(big_op, big_recs, rank_cap=1, max_iterations=200,
                           loss_threshold=1e-10, gradient_tolerance=1e-12, time_limit=30.0)
print('  big fit stop=', res_big.stop, 'loss=', res_big.loss, 'steps=', len(res_big.steps),
      'time=%.2f' % (time.monotonic() - t0), 'ranks=', res_big.train.ranks)
check(all(r <= 1 for r in res_big.train.ranks), 'big-shape fit rank-legal')
# predictions are finite and identity-readable
bp = res_big.predictions_by_id()
check(all(math.isfinite(v) for v in bp.values()), 'big-shape predictions finite')
# derivative at a chosen input coordinate vs explicit reference formula
jcoord = (2, 1, 3, 0, 2, 1, 3, 0, 2)
# dL/dX[j] analytic via result; check it equals direct per-record formula computed in the test
ev_big = res_big._evaluation()
g_direct = 0.0
for e in ev_big.evidences:
    # A[c,j] = prod_k M_k[c_k, j_k]
    a_cj = 1.0
    for k in range(9):
        a_cj *= factors[k][e.coordinate[k]][jcoord[k]]
    g_direct += 2.0 * e.weight * e.residual * a_cj
g_res = res_big.derivative(jcoord)
check(abs(g_res - g_direct) <= max(1e-9, 1e-9 * abs(g_direct)), 'big-shape derivative matches explicit formula',
      f'{g_res} vs {g_direct} diff={abs(g_res-g_direct):.2e}')
# derivative finite-difference on the compact rank-1 parameter? Instead FD the ambient element
# by evaluating loss with a perturbed X train is hard without expansion; verify via direct formula above.
# party read path on big shards
pbig = ObservationParty('bigparty', big_op, big_recs[:20])
check(set(pbig.predictions(res_big)) == set(pbig.ids), 'big-shape party reads identities')

print('== 8. validation and protocol hygiene ==')
try:
    fit_observations(op, [], rank_cap=2)
    check(False, 'empty records rejected')
except ValueError:
    check(True, 'empty records rejected')
try:
    fit_observations(op, [Observation('x', (9, 9), 1.0)], rank_cap=2)
    check(False, 'out-of-range coordinate rejected')
except (ValueError, IndexError):
    check(True, 'out-of-range coordinate rejected')
try:
    normalize_observations([Observation('a', (0, 0), 1.0), Observation('a', (0, 1), 2.0)], op)
    check(False, 'duplicate ids rejected')
except ValueError:
    check(True, 'duplicate observation identities rejected')
try:
    fit_observations(op, recs_clean, rank_cap=0)
    check(False, 'rank_cap 0 rejected')
except ValueError:
    check(True, 'rank_cap out of range rejected')
try:
    fit_observations(op, recs_clean, max_iterations=-1)
    check(False, 'negative iterations rejected')
except ValueError:
    check(True, 'negative max_iterations rejected')
# unknown id read raises KeyError
try:
    res.prediction('does-not-exist')
    check(False, 'unknown identity raises')
except KeyError:
    check(True, 'unknown observation identity raises KeyError')

print()
if FAILURES:
    print(f'{len(FAILURES)} FAILURES:')
    for label, detail in FAILURES:
        print(' -', label, detail)
    sys.exit(1)
print('ALL ACCEPTANCE CHECKS PASSED')
