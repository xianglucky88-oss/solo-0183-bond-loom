"""Sparse rank-capped least squares over weighted observation records.

This module is a convenience facade over :mod:`bondloom.observations`,
:mod:`bondloom.fitting` and :mod:`bondloom.federated`.  It exposes the same
deterministic engine under the sparse-least-squares vocabulary.
"""
from .observations import (
    Observation, ObservationBatch, RecordEvidence, Evaluation,
    normalize_observations, coerce_observation, canonical_id_key,
    slice_output, predict_record, evaluate_records, direction_train,
    derivative_at, gradient_train, scale_train, fold_trains,
    canonical_direction, DeadlineExceeded,
)
from .fitting import (
    FitStep, FitResult, ObservationFitter, TimeBudget, fit_observations, run_fit_loop,
    solve_observation_least_squares, fit_sparse_observations,
    LOSS_THRESHOLD, GRADIENT_TOLERANCE, ITERATION_LIMIT, TIME_LIMIT,
    INITIAL_UNCONFIRMED, NO_DESCENT, NULL_DIRECTION, INVALID_STEP,
)
from .federated import (
    DirectionTerm, VerificationContribution, FitContribution,
    DerivativeContribution, ObservationParty, Party, FederatedAggregator,
    Aggregator, run_federated_fit, federated_fit_observations,
)

Record = Observation
ObservationRecord = Observation
SparseRecord = Observation
RecordBatch = ObservationBatch

solve_sparse_least_squares = fit_observations
solve_observation_fit = fit_observations
fit_sparse = fit_observations
fit_observation_tensor = fit_observations
distributed_fit = run_federated_fit
run_distributed_fit = run_federated_fit

__all__ = (
    'Observation', 'Record', 'ObservationRecord', 'SparseRecord',
    'ObservationBatch', 'RecordBatch', 'RecordEvidence', 'Evaluation',
    'FitStep', 'FitResult', 'ObservationFitter', 'TimeBudget', 'ObservationParty', 'Party',
    'FederatedAggregator', 'Aggregator', 'DirectionTerm',
    'VerificationContribution', 'FitContribution', 'DerivativeContribution',
    'fit_observations', 'solve_sparse_least_squares',
    'solve_observation_least_squares', 'solve_observation_fit',
    'fit_sparse_observations', 'fit_sparse', 'fit_observation_tensor',
    'run_federated_fit', 'federated_fit_observations', 'distributed_fit',
    'run_distributed_fit', 'normalize_observations', 'coerce_observation',
    'canonical_id_key', 'slice_output', 'predict_record',
    'evaluate_records', 'direction_train', 'derivative_at', 'gradient_train',
    'scale_train', 'fold_trains', 'canonical_direction', 'DeadlineExceeded',
    'run_fit_loop', 'LOSS_THRESHOLD', 'GRADIENT_TOLERANCE', 'ITERATION_LIMIT',
    'TIME_LIMIT', 'INITIAL_UNCONFIRMED', 'NO_DESCENT', 'NULL_DIRECTION',
    'INVALID_STEP',
)
