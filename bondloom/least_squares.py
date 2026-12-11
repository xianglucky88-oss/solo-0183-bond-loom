"""Rank-capped least squares with accepted steps tested against the original operator."""
from dataclasses import dataclass
from math import hypot, isfinite
from .addition import combine
from .controls import controls
from .core import Core
from .operator_algebra import adjoint, apply_operator
from .rounding import round_train
from .sweep import left_normalize
from .train import Train


@dataclass(frozen=True, slots=True)
class LeastSquaresStep:
    residual: float
    normal_residual: float
    ranks: tuple[int, ...]
    step_size: float
    truncation: float
    rejected_trials: int


@dataclass(frozen=True, slots=True)
class LeastSquares:
    train: Train
    stop: str
    steps: tuple[LeastSquaresStep, ...]


def _stable_norm(train):
    return hypot(*left_normalize(train).cores[-1].values)


def _zero(shape):
    return Train(tuple(Core(1, size, 1, (0.0,) * size) for size in shape))


def solve_least_squares(operator, target, initial=None, *, rank_cap=8, rounding_tolerance=1e-12,
                        target_tolerance=1e-9, gradient_tolerance=1e-9, iterations=50, max_trials=8,
                        term_limit=12_000_000):
    if target.shape != operator.output_shape or (initial is not None and initial.shape != operator.input_shape):
        raise ValueError('least-squares tensors must match the operator axes')
    controls(len(operator.input_shape) - 1, rounding_tolerance, rank_cap, 1.0, False)
    if (any(not isfinite(tol) or tol < 0 for tol in (target_tolerance, gradient_tolerance))
            or type(iterations) is not int or not 0 <= iterations <= 256
            or type(max_trials) is not int or not 1 <= max_trials <= 32):
        raise ValueError('invalid least-squares stopping rule')
    transpose = adjoint(operator)
    initial_report = (None if initial is None else round_train(initial, rounding_tolerance, rank_cap, False))
    point = _zero(operator.input_shape) if initial_report is None else initial_report.train

    def residual(candidate):
        return combine(target, apply_operator(operator, candidate, term_limit=term_limit), -1.0)

    error = residual(point)
    size = _stable_norm(error)
    direction = apply_operator(transpose, error, term_limit=term_limit)
    gradient = _stable_norm(direction)
    records = [LeastSquaresStep(size, gradient, point.ranks, 0.0,
                                0.0 if initial_report is None else initial_report.budget_used, 0)]
    for iteration in range(iterations + 1):
        if size <= target_tolerance:
            return LeastSquares(point, 'residual_tolerance', tuple(records))
        if gradient <= gradient_tolerance:
            return LeastSquares(point, 'normal_residual_tolerance', tuple(records))
        if iteration == iterations:
            break
        image = apply_operator(operator, direction, term_limit=term_limit)
        image_norm = _stable_norm(image)
        if not image_norm:
            return LeastSquares(point, 'null_direction', tuple(records))
        quotient = gradient / image_norm
        step_size = quotient * quotient
        if not isfinite(step_size) or not step_size:
            return LeastSquares(point, 'invalid_step', tuple(records))
        for rejected in range(max_trials):
            trial = round_train(combine(point, direction, step_size), rounding_tolerance, rank_cap, False)
            trial_error = residual(trial.train)
            trial_size = _stable_norm(trial_error)
            if trial_size < size:
                break
            step_size *= 0.5
        else:
            return LeastSquares(point, 'no_descent_after_rounding', tuple(records))
        point, error, size = trial.train, trial_error, trial_size
        direction = apply_operator(transpose, error, term_limit=term_limit)
        gradient = _stable_norm(direction)
        records.append(LeastSquaresStep(size, gradient, point.ranks, step_size, trial.budget_used, rejected))
    return LeastSquares(point, 'iteration_limit', tuple(records))


# Sparse, sharded observation extension of the rank-capped least-squares entry
# point.  Re-exported here so callers can keep importing the least-squares module.
from .observations import (  # noqa: E402
    Observation, ObservationBatch, RecordEvidence, Evaluation,
    normalize_observations, evaluate_records, derivative_at,
)
from .fitting import FitStep as SparseFitStep, FitResult, ObservationFitter, fit_observations  # noqa: E402
from .federated import (  # noqa: E402
    ObservationParty, Party, FederatedAggregator, Aggregator,
    VerificationContribution, FitContribution, DerivativeContribution,
    run_federated_fit,
)

solve_sparse_least_squares = fit_observations
solve_observation_least_squares = fit_observations
fit_sparse_observations = fit_observations

