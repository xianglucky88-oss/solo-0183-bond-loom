"""Randomized small-task robustness sweep for the sparse fitter."""
import sys, math, random, time
sys.path.insert(0, '/workspace')
from bondloom import Observation, fit_observations, from_matrix, Dense, compress, materialize

def rand_matrix(rng, rows, cols):
    return tuple(tuple(round(rng.uniform(-1.5, 1.5), 4) for _ in range(cols)) for _ in range(rows))

def dense_apply(M, x):
    return [sum(M[r][k] * x[k] for k in range(len(x))) for r in range(len(M))]

def coord_list(shape):
    out = [()]
    for s in shape:
        out = [p + (i,) for p in out for i in range(s)]
    return out

cases = [
    ((2, 3), (2, 3), 2, 600),
    ((2, 2, 3), (2, 2, 3), 3, 600),
    ((2, 2, 2, 2), (2, 2, 2, 2), 4, 800),
    ((3, 3), (3, 3), 3, 800),
]
rng = random.Random(20261211)
worst = 0.0
for shape, ishape, cap, maxit in cases:
    po, pi = math.prod(shape), math.prod(ishape)
    M = rand_matrix(rng, po, pi)
    # ensure reasonable conditioning by adding a diagonal-ish boost for square cases
    if po == pi:
        M = tuple(tuple(M[r][c] + (2.0 if r == c else 0.0) for c in range(pi)) for r in range(po))
    op = from_matrix(M, shape, ishape, rank_cap=min(32, max(po, pi))).operator
    xtrue = tuple(round(rng.uniform(-2, 2), 3) for _ in range(pi))
    ytrue = dense_apply(M, xtrue)
    coords = coord_list(shape)
    # use a random subset but at least pi records for identifiability where possible
    nrec = min(len(coords), max(pi + 2, 10))
    chosen = rng.sample(coords, nrec)
    records = []
    for i, c in enumerate(chosen):
        row = sum(c[k] * math.prod(shape[k+1:]) for k in range(len(shape)))
        records.append(Observation(f'r{i}', c, ytrue[row], rng.choice([1.0, 0.5, 2.0, 1.5])))
    # duplicate coordinate with different weight/reading
    c0 = chosen[0]; row0 = sum(c0[k] * math.prod(shape[k+1:]) for k in range(len(shape)))
    records.append(Observation('dup1', c0, ytrue[row0], 3.0))
    t0 = time.monotonic()
    res = fit_observations(op, records, rank_cap=cap, max_iterations=maxit,
                           loss_threshold=1e-9, gradient_tolerance=1e-12)
    dt = time.monotonic() - t0
    xhat = materialize(res.train).values
    # compare in the operator's input row-major ordering
    err = max(abs(a - b) for a, b in zip(xhat, xtrue)) if pi <= 64 else float('nan')
    losses = [s.loss for s in res.steps]
    mono = all(losses[i+1] < losses[i] for i in range(len(losses)-1))
    ranks_ok = all(r <= cap for r in res.train.ranks)
    worst = max(worst, err if math.isfinite(err) else 0)
    print(f'shape={shape} pi={pi} nrec={len(records)} cap={cap} stop={res.stop} '
          f'L={res.loss:.2e} steps={len(res.steps)} xerr={err:.2e} mono={mono} ranks_ok={ranks_ok} '
          f't={dt:.2f}s')
    assert res.trusted and ranks_ok and mono
    assert res.loss < 1e-5, (shape, res.stop, res.loss)
    if pi <= 12:
        assert err < 1e-3, (shape, err, res.stop, res.loss)
print('SWEEP OK worst small-xerr=', worst)
