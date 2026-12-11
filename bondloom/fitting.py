"""Deterministic rank-capped weighted least squares over sparse records.

The solver follows the same accepted-step discipline as
:func:`bondloom.solve_least_squares`: every candidate is projected to the rank
cap, then its *full-batch* weighted loss is re-evaluated from every raw record
with the original operator; a step is accepted only when the verified loss
strictly decreases, with halved line-search trials on failure.

All reductions use the canonical observation-id order established by
:func:`bondloom.observations.normalize_observations`, which makes the accepted
loss sequence, identity predictions and derivatives invariant to record
sharding and contribution reply order.
"""
from dataclasses import dataclass
from math import fsum, isfinite, sqrt
from time import monotonic
from typing import Callable, Hashable, Sequence

from .addition import combine
from .controls import controls
from .core import Core
from .observations import (
    DeadlineExceeded, Evaluation, Observation, RecordEvidence, ObservationBatch,
    derivative_at, direction_train, evaluate_records, normalize_observations,
    record_responses,
)
from .rounding import round_train
from .train import Train

__all__ = ('FitStep', 'FitResult', 'TimeBudget', 'fit_observations',
           'solve_observation_least_squares', 'fit_sparse_observations',
           'RUN_STOP_REASONS')

LOSS_THRESHOLD = 'loss_threshold'
GRADIENT_TOLERANCE = 'gradient_tolerance'
ITERATION_LIMIT = 'iteration_limit'
TIME_LIMIT = 'time_limit'
INITIAL_UNCONFIRMED = 'initial_unconfirmed'
NO_DESCENT = 'no_descent_after_rounding'
NULL_DIRECTION = 'null_direction'
INVALID_STEP = 'invalid_step'

RUN_STOP_REASONS = (LOSS_THRESHOLD, GRADIENT_TOLERANCE, ITERATION_LIMIT,
                    TIME_LIMIT, INITIAL_UNCONFIRMED, NO_DESCENT,
                    NULL_DIRECTION, INVALID_STEP)

SUCCESS_STOPS = frozenset((LOSS_THRESHOLD, GRADIENT_TOLERANCE))


@dataclass(frozen=True, slots=True)
class FitStep:
    """One trusted point in the accepted-loss trajectory.

    ``index == 0`` is the confirmed initial point; later indices are accepted
    updates.  ``loss`` is the complete weighted sum over every raw record and
    ``decrease`` is the verified loss drop from the previous trusted point.
    """

    index: int
    loss: float
    previous_loss: float | None
    decrease: float
    ranks: tuple[int, ...]
    step_size: float
    rejected_trials: int
    direction_norm: float


@dataclass(frozen=True, slots=True)
class FitResult:
    """Last rank-legal trusted result plus its verifiable trajectory."""

    operator: object
    records: tuple[Observation, ...]
    train: Train
    stop: str
    trusted: bool
    loss: float | None
    steps: tuple[FitStep, ...]
    evidences: tuple[RecordEvidence, ...]
    elapsed: float
    time_limit: float | None

    @property
    def success(self) -> bool:
        return self.trusted and self.stop in SUCCESS_STOPS

    @property
    def converged(self) -> bool:
        return self.success or (self.trusted and self.loss is not None and self.loss <= 0.0)

    @property
    def predictions(self) -> tuple[float, ...]:
        """Predictions in canonical (sorted observation id) record order."""
        if self.evidences:
            return tuple(evidence.prediction for evidence in self.evidences)
        return tuple(_live_prediction(self.operator, self.train, record)
                     for record in self.records)

    def prediction(self, observation_id: Hashable) -> float:
        """Read the last trusted prediction by the original observation id."""
        for evidence in self.evidences:
            if evidence.id == observation_id:
                return evidence.prediction
        for record in self.records:
            if record.id == observation_id:
                return _live_prediction(self.operator, self.train, record)
        raise KeyError(f'unknown observation identity: {observation_id!r}')

    def predictions_by_id(self) -> dict[Hashable, float]:
        return {record.id: self.prediction(record.id) for record in self.records}

    def evidence_for(self, observation_id: Hashable):
        for evidence in self.evidences:
            if evidence.id == observation_id:
                return evidence
        raise KeyError(f'unknown observation identity: {observation_id!r}')

    def derivative(self, coordinate: Sequence[int]) -> float:
        """d L / d X[coordinate] at the returned trusted train.

        The derivative holds every other ambient input element fixed; the rank
        cap only constrained the fitted train that is being differentiated.
        """
        evaluation = self._evaluation()
        return derivative_at(self.operator, coordinate, evaluation)

    def derivatives(self, coordinates: Sequence[Sequence[int]]) -> tuple[float, ...]:
        evaluation = self._evaluation()
        return tuple(derivative_at(self.operator, coordinate, evaluation)
                    for coordinate in coordinates)

    def gradient_train(self) -> Train:
        from .observations import gradient_train
        return gradient_train(self.operator, self._evaluation())

    def verify(self, train: Train | None = None) -> Evaluation:
        """Recompute the full-batch evidence/loss for ``train`` (default: result)."""
        point = self.train if train is None else train
        return evaluate_records(self.operator, point, self.records)

    def loss_at(self, train: Train) -> float:
        return self.verify(train).loss

    def _evaluation(self) -> Evaluation:
        if self.evidences:
            loss = fsum(evidence.term for evidence in self.evidences)
            return Evaluation(self.records, tuple(self.evidences), loss)
        return evaluate_records(self.operator, self.train, self.records)


class TimeBudget:
    """Monotonic deadline shared by the run and cooperative contractions."""

    __slots__ = ('limit', 'clock', 'deadline')

    def __init__(self, time_limit: float | None, clock: Callable[[], float]):
        self.limit = time_limit
        self.clock = clock
        self.deadline = None if time_limit is None else clock() + time_limit

    def check(self) -> None:
        if self.deadline is not None and self.clock() >= self.deadline:
            raise DeadlineExceeded('processing time limit reached')


def _live_prediction(operator, point, record):
    from .observations import predict_record
    return predict_record(operator, point, record)


def _zero_train(shape: tuple[int, ...]) -> Train:
    return Train(tuple(Core(1, size, 1, (0.0,) * size) for size in shape))


def _prepare_initial(operator, initial, rank_cap: int, rounding_tolerance: float) -> Train:
    if initial is None:
        return _zero_train(operator.input_shape)
    if isinstance(initial, Train):
        point = initial
    else:
        from .dense import Dense
        from .decompose import compress
        if isinstance(initial, Dense):
            point = compress(initial, rounding_tolerance, rank_cap, False).train
        else:
            raise TypeError('initial point must be a Train or Dense tensor')
    if point.shape != operator.input_shape:
        raise ValueError('initial train must match the operator input axes')
    if max(point.ranks) > rank_cap:
        point = round_train(point, rounding_tolerance, rank_cap, False).train
    return point


def _trial_point(point: Train, direction: Train, alpha: float,
                 rank_cap: int, rounding_tolerance: float) -> Train:
    """Build ``round_cap(point + alpha D)`` with a bounded-direction fallback."""
    try:
        combined = combine(point, direction, alpha)
        return round_train(combined, rounding_tolerance, rank_cap, False).train
    except ValueError:
        capped_direction = round_train(direction, rounding_tolerance, rank_cap, False).train
        combined = combine(point, capped_direction, alpha)
        return round_train(combined, rounding_tolerance, rank_cap, False).train


def _validate_options(rank_cap, max_iterations, max_trials, rounding_tolerance,
                      loss_threshold, gradient_tolerance, time_limit):
    if type(rank_cap) is not int or not 1 <= rank_cap <= 64:
        raise ValueError('rank_cap must be an int in [1, 64]')
    if type(max_iterations) is not int or not 0 <= max_iterations <= 100_000:
        raise ValueError('max_iterations must be an int in [0, 100000]')
    if type(max_trials) is not int or not 1 <= max_trials <= 32:
        raise ValueError('max_trials must be an int in [1, 32]')
    for name, value in (('rounding_tolerance', rounding_tolerance),
                       ('loss_threshold', loss_threshold),
                       ('gradient_tolerance', gradient_tolerance)):
        if not isfinite(value) or value < 0:
            raise ValueError(f'{name} must be finite and non-negative')
    if time_limit is not None and (not isfinite(time_limit) or time_limit < 0):
        raise ValueError('time_limit must be a finite non-negative number of seconds or None')


def run_fit_loop(*, operator, batch: ObservationBatch, initial: Train,
                 rank_cap: int, rounding_tolerance: float, max_iterations: int,
                 max_trials: int, loss_threshold: float, gradient_tolerance: float,
                 time_limit: float | None, clock: Callable[[], float],
                 verify: Callable[[Train, Callable[[], None]], Evaluation],
                 direction: Callable[[Train, Evaluation, Callable[[], None]], Train]) -> FitResult:
    """Shared deterministic accepted-step loop used by local and federated backends."""
    started = clock()
    budget = TimeBudget(time_limit, clock)
    records = batch.records

    def finish(stop: str, point: Train, evaluation: Evaluation | None,
               steps: tuple[FitStep, ...], trusted: bool) -> FitResult:
        evidences = () if evaluation is None else evaluation.evidences
        loss = None if evaluation is None else evaluation.loss
        return FitResult(operator, records, point, stop, trusted, loss, steps,
                         evidences, clock() - started, time_limit)

    # Confirm the initial rank-legal point with the complete raw batch.
    try:
        budget.check()
        initial_evaluation = verify(initial, budget.check)
    except DeadlineExceeded:
        return finish(INITIAL_UNCONFIRMED, initial, None, (), False)

    if not all(isfinite(term) for evidence in initial_evaluation.evidences
              for term in (evidence.prediction, evidence.term)):
        return finish(INVALID_STEP, initial, None, (), False)

    initial_loss = initial_evaluation.loss
    steps = [FitStep(0, initial_loss, None, 0.0, initial.ranks, 0.0, 0, float('nan'))]
    point = initial
    current = initial_evaluation
    # Deterministic Fletcher-Reeves conjugate-gradient momentum state.  It is
    # local to this canonical run, so sharding/reply-order variants share the
    # exact same trajectory; every update still passes the verified descent.
    cg_prev_direction = None
    cg_prev_dn2 = None

    for iteration in range(max_iterations + 1):
        try:
            budget.check()
        except DeadlineExceeded:
            return finish(TIME_LIMIT, point, current, tuple(steps), True)

        if current.loss <= loss_threshold:
            return finish(LOSS_THRESHOLD, point, current, tuple(steps), True)

        try:
            d_train = direction(point, current, budget.check)
            d_responses = record_responses(operator, d_train, records,
                                            check_time=budget.check)
            d_num_terms, d_den_terms = [], []
            for evidence, response in zip(current.evidences, d_responses, strict=True):
                error = evidence.value - evidence.prediction  # y - p
                d_num_terms.append(evidence.weight * error * response)
                d_den_terms.append(evidence.weight * response * response)
            dn2 = fsum(d_num_terms)
            dden = fsum(d_den_terms)
            g_norm = sqrt(max(0.0, dn2))
        except DeadlineExceeded:
            return finish(TIME_LIMIT, point, current, tuple(steps), True)

        if not isfinite(g_norm):
            return finish(INVALID_STEP, point, current, tuple(steps), True)
        if g_norm <= gradient_tolerance:
            return finish(GRADIENT_TOLERANCE, point, current, tuple(steps), True)
        if dn2 <= 0.0 or dden <= 0.0:
            return finish(NULL_DIRECTION, point, current, tuple(steps), True)
        if iteration == max_iterations:
            return finish(ITERATION_LIMIT, point, current, tuple(steps), True)

        # Build the CG search direction P = D + beta * P_prev.  Momentum is
        # only a proposal: the line search and the verified full-batch loss
        # test below remain the sole acceptance criterion.
        restart = (cg_prev_direction is None or cg_prev_dn2 is None
                   or iteration % 25 == 0)
        search = d_train
        beta = 0.0
        if not restart:
            beta_raw = dn2 / cg_prev_dn2 if cg_prev_dn2 > 0.0 else 0.0
            if isfinite(beta_raw) and beta_raw > 0.0:
                beta = min(2.0, beta_raw)
            if beta > 0.0:
                try:
                    search = combine(d_train, cg_prev_direction, beta)
                except ValueError:
                    search, beta = d_train, 0.0
        try:
            s_responses = (d_responses if search is d_train
                           else record_responses(operator, search, records,
                                                  check_time=budget.check))
            s_num = fsum(evidence.weight * (evidence.value - evidence.prediction) * response
                         for evidence, response in zip(current.evidences, s_responses, strict=True))
            s_den = fsum(evidence.weight * response * response
                         for evidence, response in zip(current.evidences, s_responses, strict=True))
        except DeadlineExceeded:
            return finish(TIME_LIMIT, point, current, tuple(steps), True)
        if not isfinite(s_num) or not isfinite(s_den) or s_num <= 0.0 or s_den <= 0.0:
            # Momentum lost the observed descent direction; restart at D.
            search = d_train
            s_num, s_den = dn2, dden
        alpha = s_num / s_den
        if not isfinite(alpha) or alpha <= 0:
            return finish(INVALID_STEP, point, current, tuple(steps), True)

        accepted_evaluation = None
        accepted_point = None
        used_alpha = alpha
        rejected = 0
        for rejected in range(max_trials):
            trial_alpha = alpha * (0.5 ** rejected)
            try:
                trial_point = _trial_point(point, search, trial_alpha,
                                           rank_cap, rounding_tolerance)
                trial_evaluation = verify(trial_point, budget.check)
            except DeadlineExceeded:
                return finish(TIME_LIMIT, point, current, tuple(steps), True)
            if trial_evaluation.loss < current.loss:
                accepted_evaluation = trial_evaluation
                accepted_point = trial_point
                used_alpha = trial_alpha
                break
        if accepted_evaluation is None or accepted_point is None:
            return finish(NO_DESCENT, point, current, tuple(steps), True)

        decrease = current.loss - accepted_evaluation.loss
        steps.append(FitStep(
            index=len(steps), loss=accepted_evaluation.loss,
            previous_loss=current.loss, decrease=decrease,
            ranks=accepted_point.ranks, step_size=used_alpha,
            rejected_trials=rejected, direction_norm=g_norm))
        # Keep the momentum predecessor rank-bounded for the next CG ratio.
        try:
            cg_prev_direction = round_train(search, rounding_tolerance, rank_cap, False).train
        except Exception:
            cg_prev_direction = None
        cg_prev_dn2 = dn2
        point = accepted_point
        current = accepted_evaluation

    return finish(ITERATION_LIMIT, point, current, tuple(steps), True)


def fit_observations(operator, observations, initial=None, *,
                     rank_cap: int = 8, rounding_tolerance: float = 1e-12,
                     max_iterations: int = 120, iterations: int | None = None,
                     max_trials: int = 8,
                     loss_threshold: float = 0.0, gradient_tolerance: float = 1e-10,
                     time_limit: float | None = None, timeout: float | None = None,
                     clock: Callable[[], float] = monotonic) -> FitResult:
    """Fit the operator's input train to all weighted sparse records.

    Parameters
    ----------
    operator:
        Fixed matrix-product operator mapping ``input_shape`` to
        ``output_shape``.
    observations:
        Records (:class:`~bondloom.observations.Observation` or accepted
        tuple/mapping forms).  Every raw record contributes its weighted squared
        residual to the full-batch loss.
    initial:
        Optional rank-legal :class:`~bondloom.train.Train` (or ``Dense``) start
        point; defaults to the zero train.  A start above ``rank_cap`` is
        recompressed to the cap and its loss is confirmed at that legal point.
    rank_cap:
        Maximum internal bond rank of the returned fitted train.
    max_iterations / iterations:
        Maximum number of accepted updates (the initial confirmation is step 0);
        ``iterations`` is an alias following :func:`solve_least_squares`.
    time_limit / timeout:
        Wall-clock seconds from submission to return; ``None`` means no limit.
    loss_threshold:
        Stop successfully as soon as the verified full-batch loss is at most
        this value (default ``0`` disables threshold early-stop).

    The returned :class:`FitResult` always carries the last rank-legal point
    with a confirmed full-batch loss unless even the initial confirmation could
    not complete (``trusted is False`` and ``stop == 'initial_unconfirmed'``).
    """
    if iterations is not None:
        max_iterations = iterations
    if timeout is not None:
        time_limit = timeout
    _validate_options(rank_cap, max_iterations, max_trials, rounding_tolerance,
                      loss_threshold, gradient_tolerance, time_limit)
    controls(len(operator.input_shape) - 1, rounding_tolerance, rank_cap, 1.0, False)
    batch = normalize_observations(observations, operator)
    initial_point = _prepare_initial(operator, initial, rank_cap, rounding_tolerance)
    cache = {}

    def verify(point: Train, check_time: Callable[[], None]) -> Evaluation:
        return evaluate_records(operator, point, batch.records, cache=cache,
                                check_time=check_time)

    def direction(point: Train, evaluation: Evaluation,
                  check_time: Callable[[], None]) -> Train:
        return direction_train(operator, evaluation, cache=cache, rank_cap=rank_cap,
                                rounding_tolerance=rounding_tolerance)

    return run_fit_loop(operator=operator, batch=batch, initial=initial_point,
                        rank_cap=rank_cap, rounding_tolerance=rounding_tolerance,
                        max_iterations=max_iterations, max_trials=max_trials,
                        loss_threshold=loss_threshold,
                        gradient_tolerance=gradient_tolerance,
                        time_limit=time_limit, clock=clock,
                        verify=verify, direction=direction)


class ObservationFitter:
    """Class-style entry point wrapping :func:`fit_observations`.

    Defaults are stored at construction and may be overridden per ``run`` call;
    the same canonical deterministic engine is used every time.
    """

    def __init__(self, operator, observations, *, rank_cap: int = 8,
                 rounding_tolerance: float = 1e-12, max_iterations: int = 120,
                 max_trials: int = 8, loss_threshold: float = 0.0,
                 gradient_tolerance: float = 1e-10, time_limit: float | None = None):
        self.operator = operator
        self.observations = observations
        self.defaults = dict(rank_cap=rank_cap, rounding_tolerance=rounding_tolerance,
                             max_iterations=max_iterations, max_trials=max_trials,
                             loss_threshold=loss_threshold,
                             gradient_tolerance=gradient_tolerance,
                             time_limit=time_limit)

    def run(self, initial=None, **overrides) -> FitResult:
        options = dict(self.defaults)
        options.update(overrides)
        return fit_observations(self.operator, self.observations, initial=initial, **options)

    fit = run


# Descriptive aliases for callers that prefer the least-squares vocabulary.
solve_observation_least_squares = fit_observations
fit_sparse_observations = fit_observations
