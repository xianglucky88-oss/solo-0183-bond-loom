"""Sparse weighted observation records for rank-capped matrix-product fitting.

An observation references one output coordinate of a fixed matrix-product
operator ``A``.  The fitted tensor is the operator's *input* train ``X`` and the
prediction of record ``r`` is ``(A X)[c_r]`` evaluated without materializing the
full output tensor.

The full-batch objective is

    L(X) = sum_r weight_r * (prediction_r(X) - reading_r)**2

and every reduction is performed in one canonical total order (observation id
key) so that different shardings or reply orders produce identical arithmetic.
"""
from dataclasses import dataclass, field
from math import fsum, isfinite
from typing import Any, Callable, Hashable, Sequence

from .axes import coordinates
from .core import Core
from .inner import inner
from .entry import value_at
from .operators import Operator
from .train import Train

__all__ = (
    'Observation', 'RecordEvidence', 'ObservationBatch', 'normalize_observations',
    'coerce_observation', 'canonical_id_key', 'slice_output', 'slice_cache',
    'predict_record', 'evaluate_records', 'Evaluation', 'direction_train',
    'record_responses', 'derivative_at', 'scale_train', 'fold_trains',
    'DeadlineExceeded',
)


class DeadlineExceeded(Exception):
    """Raised cooperatively when a run passes its processing deadline."""


def canonical_id_key(observation_id: Hashable) -> tuple[str, str]:
    """Total order key stable across processes and mixed id types."""
    return (type(observation_id).__name__, repr(observation_id))


@dataclass(frozen=True, slots=True)
class Observation:
    """One raw weighted reading at an output coordinate.

    ``id`` is the original observation identity used later to read the last
    trusted prediction.  Several records may share one output coordinate; their
    weights and readings may differ.
    """

    id: Hashable
    coordinate: tuple[int, ...]
    value: float
    weight: float = 1.0

    def __post_init__(self):
        if self.id is None or not isinstance(self.id, Hashable):
            raise ValueError('observation requires a hashable identity')
        coordinate = tuple(self.coordinate)
        if not coordinate or any(type(i) is not int for i in coordinate):
            raise ValueError('observation coordinate must be a tuple of ints')
        value = float(self.value)
        weight = float(self.weight)
        if not isfinite(value) or not isfinite(weight) or weight < 0.0:
            raise ValueError('observation readings and weights must be finite and non-negative')
        object.__setattr__(self, 'coordinate', coordinate)
        object.__setattr__(self, 'value', value)
        object.__setattr__(self, 'weight', weight)


@dataclass(frozen=True, slots=True)
class RecordEvidence:
    """Verifiable per-record result at one trusted candidate tensor."""

    id: Hashable
    coordinate: tuple[int, ...]
    value: float
    weight: float
    prediction: float
    residual: float   # prediction - reading
    term: float        # weight * residual**2


@dataclass(frozen=True, slots=True)
class Evaluation:
    """Canonical full-batch evidence and its fsum-aggregated loss."""

    records: tuple[Observation, ...]
    evidences: tuple[RecordEvidence, ...]
    loss: float

    @property
    def by_id(self) -> dict[Hashable, RecordEvidence]:
        return {evidence.id: evidence for evidence in self.evidences}

    def prediction(self, observation_id: Hashable) -> float:
        for evidence in self.evidences:
            if evidence.id == observation_id:
                return evidence.prediction
        raise KeyError(f'unknown observation identity: {observation_id!r}')


@dataclass(frozen=True, slots=True)
class ObservationBatch:
    """Canonical, identity-unique collection of raw records."""

    records: tuple[Observation, ...]
    by_id: dict[Hashable, Observation] = field(default_factory=dict)

    def __len__(self):
        return len(self.records)

    def ids(self) -> tuple[Hashable, ...]:
        return tuple(record.id for record in self.records)


def _coerce_mapping(obj: Any) -> dict[str, Any] | None:
    if isinstance(obj, Observation):
        return {'id': obj.id, 'coordinate': obj.coordinate, 'value': obj.value,
                'weight': obj.weight}
    if isinstance(obj, dict):
        def pick(*names):
            for name in names:
                if name in obj:
                    return obj[name]
            raise KeyError(f'observation mapping missing one of {names}')
        return {
            'id': pick('id', 'identity', 'observation_id', 'record_id', 'key'),
            'coordinate': pick('coordinate', 'coords', 'coord', 'point', 'output',
                               'output_coordinate', 'location'),
            'value': pick('value', 'reading', 'target', 'y', 'measurement'),
            'weight': obj.get('weight', obj.get('w', 1.0)),
        }
    if hasattr(obj, 'id') and hasattr(obj, 'coordinate') and hasattr(obj, 'value'):
        return {'id': obj.id, 'coordinate': obj.coordinate, 'value': obj.value,
                'weight': getattr(obj, 'weight', 1.0)}
    return None


def coerce_observation(obj: Any, *, index: int | None = None,
                       operator: Operator | None = None) -> Observation:
    """Accept :class:`Observation`, mappings, attribute objects or tuples.

    Tuple forms are ``(id, coordinate, value)``,
    ``(id, coordinate, value, weight)`` or the two-element
    ``(coordinate, value)`` (an generated identity is assigned).
    """
    mapped = _coerce_mapping(obj)
    if mapped is not None:
        obs = Observation(mapped['id'], tuple(mapped['coordinate']),
                          mapped['value'], mapped['weight'])
    elif isinstance(obj, (tuple, list)):
        if len(obj) == 2 and isinstance(obj[0], (tuple, list)):
            obs = Observation(f'__record_{index if index is not None else 0}',
                              tuple(obj[0]), float(obj[1]), 1.0)
        elif len(obj) == 3 and isinstance(obj[0], (tuple, list)) and _is_real_number(obj[1]) and _is_real_number(obj[2]):
            # (coordinate, reading, weight) without an explicit identity.
            obs = Observation(f'__record_{index if index is not None else 0}',
                              tuple(obj[0]), float(obj[1]), float(obj[2]))
        elif len(obj) in (3, 4):
            obs = Observation(obj[0], tuple(obj[1]), float(obj[2]),
                              float(obj[3]) if len(obj) == 4 else 1.0)
        else:
            raise ValueError('unsupported observation tuple shape')
    else:
        raise TypeError(f'unsupported observation record: {type(obj).__name__}')
    if operator is not None:
        coordinates(operator.output_shape, obs.coordinate)
    return obs


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(float(value))


def normalize_observations(observations: Sequence[Any], operator: Operator | None = None) -> ObservationBatch:
    """Validate records, enforce unique identities and sort by canonical id."""
    raw = tuple(observations)
    records = tuple(coerce_observation(item, index=i, operator=operator) for i, item in enumerate(raw))
    if not records:
        raise ValueError('at least one observation is required')
    seen: dict[Hashable, None] = {}
    for record in records:
        if record.id in seen:
            raise ValueError(f'duplicate observation identity: {record.id!r}')
        seen[record.id] = None
    ordered = tuple(sorted(records, key=lambda record: canonical_id_key(record.id)))
    return ObservationBatch(ordered, {record.id: record for record in ordered})


def slice_output(operator: Operator, coordinate: Sequence[int]) -> Train:
    """Slice the MPO at one output coordinate.

    The returned train has ``operator.input_shape`` as its physical axes and
    core ``(a, j, b)`` equal to the operator core entry at paired index
    ``output_coord[k] * input_size[k] + j``.  This is the column
    ``A[coordinate, :]`` of the operator as a train.
    """
    coordinate = coordinates(operator.output_shape, tuple(coordinate))
    cores = []
    for core, out_size, in_size, pos in zip(operator.train.cores,
                                            operator.output_shape,
                                            operator.input_shape, coordinate, strict=True):
        base = pos * in_size
        values = tuple(core.at(a, base + j, b)
                       for a in range(core.left)
                       for j in range(in_size)
                       for b in range(core.right))
        cores.append(Core(core.left, in_size, core.right, values))
    return Train(tuple(cores))


def slice_cache(operator: Operator) -> dict[tuple[int, ...], Train]:
    return {}


def predict_record(operator: Operator, point: Train, record: Observation,
                   cache: dict[tuple[int, ...], Train] | None = None) -> float:
    """Predict one record's output coordinate for a candidate input train.

    The operator slice ``A[c, :]`` is itself a train on the input axes, so the
    prediction is the two-train inner contraction ``<A[c, :], X>``.
    """
    if cache is None:
        cache = {}
    sliced = cache.get(record.coordinate)
    if sliced is None:
        sliced = slice_output(operator, record.coordinate)
        cache[record.coordinate] = sliced
    return inner(sliced, point)


def _check_time(check_time: Callable[[], None] | None) -> None:
    if check_time is not None:
        check_time()


def evaluate_records(operator: Operator, point: Train, records: Sequence[Observation],
                     cache: dict[tuple[int, ...], Train] | None = None,
                     check_time: Callable[[], None] | None = None) -> Evaluation:
    """Compute every raw record's evidence and the canonical full-batch loss."""
    if point.shape != operator.input_shape:
        raise ValueError('fitted train must match the operator input axes')
    if cache is None:
        cache = slice_cache(operator)
    evidences = []
    terms = []
    for record in records:
        _check_time(check_time)
        prediction = predict_record(operator, point, record, cache)
        residual = prediction - record.value
        term = record.weight * residual * residual
        terms.append(term)
        evidences.append(RecordEvidence(record.id, record.coordinate, record.value,
                                        record.weight, prediction, residual, term))
    return Evaluation(tuple(records), tuple(evidences), fsum(terms))


def scale_train(train: Train, factor: float) -> Train:
    """Scale the represented tensor by ``factor``.

    A tensor-train contraction touches exactly one entry of the first core per
    coordinate path, so scaling the first core alone scales the whole train
    (scaling every core would raise the factor to the number of axes).
    """
    if factor == 1.0:
        return train
    first = train.cores[0]
    scaled_first = Core(first.left, first.size, first.right,
                        tuple(value * factor for value in first.values))
    return Train((scaled_first, *train.cores[1:]))


def fold_trains(pieces: Sequence[Train], *, rank_cap: int | None = None,
                rounding_tolerance: float = 1e-13) -> Train:
    """Sum trains in the given (canonical) order via direct-sum addition.

    If a direct-sum core would exceed the library workspace guard the
    accumulator is recompressed to ``rank_cap`` (when given) with a tight
    budget.  The fold order is always the caller's canonical order, so the same
    ordered pieces always yield the same train.
    """
    if not pieces:
        raise ValueError('cannot fold an empty train sequence')
    accumulator = pieces[0]
    for piece in pieces[1:]:
        try:
            from .addition import combine
            accumulator = combine(accumulator, piece, 1.0)
        except ValueError:
            if rank_cap is None:
                raise
            from .rounding import round_train
            accumulator = round_train(accumulator, rounding_tolerance, rank_cap, False).train
            from .addition import combine
            accumulator = combine(accumulator, piece, 1.0)
    return accumulator


# Above these sizes the exact direct-sum direction would force large Jacobi
# SVDs in the trial projection; large batches instead accumulate the direction
# with an incremental rank-capped rounding (same canonical piece order).
DIRECTION_EXACT_MAX_RECORDS = 24
_HEAVY_MIN_SIDE = 16
_HEAVY_AREA = 4096


def _trial_rounding_heavy(direction: Train, rank_cap: int) -> bool:
    """Estimate whether rounding ``point + alpha*direction`` to the cap is costly.

    The current point always has internal bonds at most ``rank_cap``; combining
    it with the direct-sum direction gives predictable core shapes.  The TT
    rounding runs one-sided Jacobi SVDs on the core unfoldings, whose cost is
    dominated by the smaller unfolding side and the matrix area.
    """
    cores = direction.cores
    shape = direction.shape
    for k, core in enumerate(cores):
        left_bond = 1 if k == 0 else rank_cap + core.left
        right_bond = 1 if k == len(cores) - 1 else rank_cap + core.right
        # left-normalize unfolding: (left*physical) x right
        m1, n1 = left_bond * core.size, right_bond
        if min(m1, n1) > _HEAVY_MIN_SIDE and m1 * n1 > _HEAVY_AREA:
            return True
        # right-cut unfolding: left x (physical*right)
        m2, n2 = left_bond, core.size * right_bond
        if min(m2, n2) > _HEAVY_MIN_SIDE and m2 * n2 > _HEAVY_AREA:
            return True
    return False


def canonical_direction(pieces: Sequence[Train], *, record_count: int,
                        rank_cap: int, rounding_tolerance: float = 1e-12) -> Train:
    """Build the canonical direction train from ordered scaled slice pieces.

    Small/cheap batches use the exact direct-sum sum.  Batches whose trial
    rounding would hit large Jacobi unfoldings use an incremental fold with a
    rank-cap recompression after every addition, keeping local SVDs small.
    Both routes consume the same canonical piece sequence and are therefore
    sharding/order invariant.
    """
    if not pieces:
        raise ValueError('cannot build an empty direction')
    exact = fold_trains(pieces)
    heavy = record_count > DIRECTION_EXACT_MAX_RECORDS or _trial_rounding_heavy(exact, rank_cap)
    if not heavy:
        return exact
    from .addition import combine
    from .rounding import round_train
    accumulator = pieces[0]
    for piece in pieces[1:]:
        combined = combine(accumulator, piece, 1.0)
        accumulator = round_train(combined, rounding_tolerance, rank_cap, False).train
    return accumulator


def direction_train(operator: Operator, evaluation: Evaluation,
                    cache: dict[tuple[int, ...], Train] | None = None,
                    *, rank_cap: int | None = None,
                    rounding_tolerance: float = 1e-12) -> Train:
    """Build the sparse normal-residual direction ``D = sum w (y-p) A[c,:]``.

    With ``residual = p - y`` each canonical piece is
    ``-weight*residual * slice_output(A, c)``; moving ``X`` along ``+D`` is the
    same descent convention as :func:`bondloom.solve_least_squares`.
    """
    if cache is None:
        cache = slice_cache(operator)
    pieces = []
    for evidence in evaluation.evidences:
        sliced = cache.get(evidence.coordinate)
        if sliced is None:
            sliced = slice_output(operator, evidence.coordinate)
            cache[evidence.coordinate] = sliced
        coefficient = evidence.weight * (evidence.value - evidence.prediction)
        pieces.append(scale_train(sliced, coefficient))
    cap = 8 if rank_cap is None else rank_cap
    return canonical_direction(pieces, record_count=len(pieces), rank_cap=cap,
                                rounding_tolerance=rounding_tolerance)


def record_responses(operator: Operator, direction: Train, records: Sequence[Observation],
                     *, term_limit: int = 10**12,
                     check_time: Callable[[], None] | None = None) -> tuple[float, ...]:
    """Return ``(A D)[c_r]`` for every record coordinate in canonical order."""
    from .operator_algebra import apply_operator
    from .probes import probe
    _check_time(check_time)
    try:
        image = apply_operator(operator, direction, term_limit=term_limit)
        return probe(image, tuple(record.coordinate for record in records))
    except ValueError:
        # Fallback: d_r = <slice_output(A, c_r), D>, contracting the low-rank
        # output slice directly with the (possibly high-bond) direction.
        from .inner import inner
        responses = []
        cache = slice_cache(operator)
        for record in records:
            _check_time(check_time)
            sliced = cache.get(record.coordinate)
            if sliced is None:
                sliced = slice_output(operator, record.coordinate)
                cache[record.coordinate] = sliced
            responses.append(inner(sliced, direction))
        return tuple(responses)


def derivative_at(operator: Operator, coordinate: Sequence[int], evaluation: Evaluation,
                  cache: dict[tuple[int, ...], Train] | None = None) -> float:
    """Analytic derivative of the full-batch loss w.r.t. one input element.

    For ``L = sum_r w_r (p_r - y_r)**2`` and the ambient input element
    ``X[j]`` (all other input elements held fixed)::

        dL / dX[j] = 2 sum_r w_r (p_r - y_r) * A[c_r, j].

    The rank cap constrains the fitted train, not this ambient derivative.
    """
    coordinate = coordinates(operator.input_shape, tuple(coordinate))
    if cache is None:
        cache = slice_cache(operator)
    terms = []
    for evidence in evaluation.evidences:
        sliced = cache.get(evidence.coordinate)
        if sliced is None:
            sliced = slice_output(operator, evidence.coordinate)
            cache[evidence.coordinate] = sliced
        entry = value_at(sliced, coordinate)
        terms.append(2.0 * evidence.weight * evidence.residual * entry)
    return fsum(terms)


def gradient_train(operator: Operator, evaluation: Evaluation) -> Train:
    """Return the ambient gradient train ``grad L = 2 sum w (p-y) A[c,:]``."""
    return scale_train(direction_train(operator, evaluation), -2.0)
