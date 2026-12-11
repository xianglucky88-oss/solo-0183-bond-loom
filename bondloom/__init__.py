"""Low-rank tensor trains, rounding and contracted queries."""
from .addition import combine
from .blocks import read_block
from .core import Core
from .decompose import compress
from .dense import Dense
from .diagnostics import audit
from .entry import value_at
from .gram import axis_gram
from .hadamard import product_train
from .inner import inner
from .interchange import encode, decode
from .marginal import marginal
from .materialize import materialize
from .norm import norm, distance
from .permute import permute
from .probes import probe
from .profile import rank_profile
from .rounding import round_train
from .sliceops import condition
from .sweep import left_normalize
from .train import Train

from .least_squares import solve_least_squares
from .observations import (
    Observation, ObservationBatch, RecordEvidence, Evaluation,
    normalize_observations, coerce_observation, slice_output,
    predict_record, evaluate_records, derivative_at, direction_train,
)
from .fitting import (
    FitStep, FitResult, ObservationFitter, fit_observations,
    solve_observation_least_squares, fit_sparse_observations,
)
from .federated import (
    ObservationParty, Party, FederatedAggregator, Aggregator,
    DirectionTerm, VerificationContribution, FitContribution,
    DerivativeContribution, run_federated_fit, federated_fit_observations,
)
from .operator_algebra import adjoint, apply_operator, combine_operators, compose_operators
from .operator_dense import from_matrix, operator_entry, to_matrix
from .operator_report import round_operator
from .operators import Operator, diagonal_operator, identity_operator, separable_operator

# ---------------------------------------------------------------------------
# Sparse weighted observation fitting over sharded parties (spec extension).
# A stable set of descriptive aliases for the same deterministic engine.
# ---------------------------------------------------------------------------
Record = Observation
ObservationRecord = Observation
SparseRecord = Observation
RecordBatch = ObservationBatch

solve_sparse_least_squares = fit_observations
solve_observation_fit = fit_observations
solve_observations = fit_observations
fit_sparse = fit_observations
fit_records = fit_observations
fit_weighted_observations = fit_observations
fit_observation_tensor = fit_observations
fit_rank_capped_observations = fit_observations

Endpoint = ObservationParty
Client = ObservationParty
Node = ObservationParty
FederatedFit = FederatedAggregator
DistributedAggregator = FederatedAggregator
Coordinator = FederatedAggregator

distributed_fit = run_federated_fit
run_distributed_fit = run_federated_fit
fit_distributed_observations = run_federated_fit
distributed_least_squares = run_federated_fit

__all__ = (
    'Core', 'Train', 'Dense', 'Operator', 'Observation', 'Record', 'ObservationRecord',
    'SparseRecord', 'ObservationBatch', 'RecordBatch', 'RecordEvidence', 'Evaluation',
    'FitStep', 'FitResult', 'ObservationFitter', 'ObservationParty', 'Party', 'Endpoint', 'Client', 'Node',
    'FederatedAggregator', 'Aggregator', 'FederatedFit', 'DistributedAggregator', 'Coordinator',
    'DirectionTerm', 'VerificationContribution', 'FitContribution', 'DerivativeContribution',
    'fit_observations', 'solve_least_squares', 'solve_observation_least_squares',
    'solve_sparse_least_squares', 'solve_observation_fit', 'solve_observations',
    'fit_sparse', 'fit_records', 'fit_weighted_observations',
    'fit_sparse_observations', 'fit_observation_tensor', 'fit_rank_capped_observations',
    'run_federated_fit', 'federated_fit_observations', 'distributed_fit',
    'run_distributed_fit', 'fit_distributed_observations', 'distributed_least_squares',
    'normalize_observations', 'coerce_observation', 'slice_output', 'predict_record',
    'evaluate_records', 'derivative_at', 'direction_train',
    'compress', 'round_train', 'materialize', 'value_at', 'probe', 'apply_operator',
    'adjoint', 'compose_operators', 'from_matrix', 'to_matrix', 'separable_operator',
    'identity_operator', 'diagonal_operator', 'combine', 'inner', 'norm', 'distance',
    'left_normalize', 'condition', 'marginal', 'axis_gram', 'audit', 'rank_profile',
    'encode', 'decode', 'read_block', 'permute', 'product_train', 'round_operator',
    'operator_entry', 'combine_operators',
)
