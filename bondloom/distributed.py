"""Distributed party/aggregator facade for sharded sparse observations."""
from .federated import (
    DirectionTerm, VerificationContribution, FitContribution,
    DerivativeContribution, ObservationParty, Party, FederatedAggregator,
    Aggregator, run_federated_fit, federated_fit_observations,
)
from .fitting import FitResult, FitStep, fit_observations
from .observations import Observation, RecordEvidence, Evaluation

Endpoint = ObservationParty
Client = ObservationParty
Node = ObservationParty
DistributedAggregator = FederatedAggregator
Coordinator = FederatedAggregator
distributed_fit = run_federated_fit
run_distributed_fit = run_federated_fit

__all__ = (
    'Observation', 'RecordEvidence', 'Evaluation', 'FitResult', 'FitStep',
    'ObservationParty', 'Party', 'Endpoint', 'Client', 'Node',
    'FederatedAggregator', 'Aggregator', 'DistributedAggregator', 'Coordinator',
    'DirectionTerm', 'VerificationContribution', 'FitContribution',
    'DerivativeContribution', 'run_federated_fit', 'federated_fit_observations',
    'distributed_fit', 'run_distributed_fit', 'fit_observations',
)
