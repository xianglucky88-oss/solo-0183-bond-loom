"""Party/aggregator protocol for sharded sparse observations.

Each :class:`ObservationParty` owns one shard of raw records and never sends
the records themselves.  It returns three kinds of contribution for a candidate
train:

* :class:`VerificationContribution` -- per-record residual evidence and the
  party's weighted loss terms (the "verification" contribution);
* :class:`FitContribution` -- canonical per-record normal-direction pieces (the
  "fit" contribution);
* :class:`DerivativeContribution` -- the party's share of
  ``dL / dX[coordinate]`` (the "derivative" contribution).

The :class:`FederatedAggregator` merges contributions keyed by the original
observation identity and always reduces in the global canonical id order.
Consequently changing the sharding or the reply order does not change the
accepted-loss sequence, identity predictions, derivatives or stop reason.
"""
from dataclasses import dataclass
from math import fsum
from time import monotonic
from typing import Callable, Hashable, Sequence

from .fitting import (
    FitResult, _prepare_initial, _validate_options, run_fit_loop,
)
from .observations import (
    Evaluation, Observation, RecordEvidence, canonical_direction, canonical_id_key,
    derivative_at, evaluate_records, normalize_observations, scale_train, slice_cache,
)
from .train import Train

__all__ = (
    'DirectionTerm', 'VerificationContribution', 'FitContribution',
    'DerivativeContribution', 'ObservationParty', 'Party',
    'FederatedAggregator', 'Aggregator', 'run_federated_fit',
    'federated_fit_observations',
)


@dataclass(frozen=True, slots=True)
class DirectionTerm:
    """One record's scaled operator-slice piece of the normal direction."""

    observation_id: Hashable
    coefficient: float   # weight * (reading - prediction)
    train: Train         # coefficient * slice_output(operator, coordinate)


@dataclass(frozen=True, slots=True)
class VerificationContribution:
    party_id: Hashable
    evidences: tuple[RecordEvidence, ...]
    loss: float


@dataclass(frozen=True, slots=True)
class FitContribution:
    party_id: Hashable
    terms: tuple[DirectionTerm, ...]


@dataclass(frozen=True, slots=True)
class DerivativeContribution:
    party_id: Hashable
    coordinate: tuple[int, ...]
    derivative: float


class ObservationParty:
    """One end holding a private shard of observation records."""

    def __init__(self, party_id: Hashable, operator, observations: Sequence):
        if party_id is None or not isinstance(party_id, Hashable):
            raise ValueError('party requires a hashable identity')
        self.party_id = party_id
        self.operator = operator
        self.batch = normalize_observations(observations, operator)
        self._cache = slice_cache(operator)

    @property
    def records(self) -> tuple[Observation, ...]:
        return self.batch.records

    @property
    def ids(self) -> tuple[Hashable, ...]:
        return self.batch.ids()

    def evaluate(self, point: Train, check_time: Callable[[], None] | None = None) -> Evaluation:
        return evaluate_records(self.operator, point, self.batch.records,
                                cache=self._cache, check_time=check_time)

    def verification(self, point: Train,
                     check_time: Callable[[], None] | None = None) -> VerificationContribution:
        evaluation = self.evaluate(point, check_time)
        return VerificationContribution(
            self.party_id, evaluation.evidences,
            fsum(evidence.term for evidence in evaluation.evidences))

    def fit(self, point: Train,
            check_time: Callable[[], None] | None = None) -> FitContribution:
        evaluation = self.evaluate(point, check_time)
        terms = []
        for evidence in evaluation.evidences:
            sliced = self._cache.get(evidence.coordinate)
            if sliced is None:
                from .observations import slice_output
                sliced = slice_output(self.operator, evidence.coordinate)
                self._cache[evidence.coordinate] = sliced
            coefficient = evidence.weight * (evidence.value - evidence.prediction)
            terms.append(DirectionTerm(evidence.id, coefficient,
                                       scale_train(sliced, coefficient)))
        return FitContribution(self.party_id, tuple(terms))

    def derivative(self, point: Train, coordinate: Sequence[int],
                   check_time: Callable[[], None] | None = None) -> DerivativeContribution:
        evaluation = self.evaluate(point, check_time)
        value = derivative_at(self.operator, coordinate, evaluation, cache=self._cache)
        return DerivativeContribution(self.party_id, tuple(coordinate), value)

    def predictions(self, result: FitResult) -> dict[Hashable, float]:
        """Read this party's records' predictions from the last trusted result."""
        return {record_id: result.prediction(record_id) for record_id in self.ids}

    def read_prediction(self, result: FitResult, observation_id: Hashable) -> float:
        if observation_id not in self.batch.by_id:
            raise KeyError(f'party {self.party_id!r} does not own observation {observation_id!r}')
        return result.prediction(observation_id)


# Short alias following the prompt's "各端" vocabulary.
Party = ObservationParty


class FederatedAggregator:
    """Collects party contributions and drives the canonical accepted-step loop."""

    def __init__(self, operator, parties: Sequence[ObservationParty]):
        parties = tuple(parties)
        if not parties:
            raise ValueError('aggregator requires at least one party')
        ids = [party.party_id for party in parties]
        if len(set(ids)) != len(ids):
            raise ValueError('party identities must be unique')
        self.operator = operator
        self.parties = parties
        self._by_party = {party.party_id: party for party in parties}
        all_records = [record for party in parties for record in party.records]
        # Global identity validation and canonical total order.
        self.batch = normalize_observations(all_records, operator)

    def _order(self, reply_order: Sequence[Hashable | int] | None) -> tuple[ObservationParty, ...]:
        if reply_order is None:
            return tuple(sorted(self.parties,
                                key=lambda party: canonical_id_key(party.party_id)))
        if reply_order and all(isinstance(token, ObservationParty) for token in reply_order):
            ordered = tuple(reply_order)
            if len(ordered) != len(self.parties) or {p.party_id for p in ordered} != set(self._by_party):
                raise ValueError('reply order must list every party exactly once')
            return ordered
        ordered = []
        for token in reply_order:
            party = None
            try:
                if token in self._by_party:
                    party = self._by_party[token]
            except TypeError:
                party = None
            if party is None and isinstance(token, int) and not isinstance(token, bool) \
                    and token in range(len(self.parties)):
                party = self.parties[token]
            if party is None:
                raise KeyError(f'unknown party in reply order: {token!r}')
            ordered.append(party)
        if len(ordered) != len(self.parties) or len({p.party_id for p in ordered}) != len(self.parties):
            raise ValueError('reply_order must list every party exactly once')
        return tuple(ordered)

    def _verifications_for_order(self, point: Train, order: tuple[ObservationParty, ...],
                                 check_time: Callable[[], None] | None = None) -> Evaluation:
        evidence_by_id: dict[Hashable, RecordEvidence] = {}
        for party in order:
            contribution = party.verification(point, check_time)
            for evidence in contribution.evidences:
                if evidence.id in evidence_by_id:
                    raise ValueError(f'duplicate observation identity across parties: {evidence.id!r}')
                evidence_by_id[evidence.id] = evidence
        evidences = tuple(evidence_by_id[record.id] for record in self.batch.records)
        return Evaluation(self.batch.records, evidences,
                          fsum(evidence.term for evidence in evidences))

    def collect_verifications(self, point: Train,
                              reply_order: Sequence[Hashable | int] | None = None,
                              check_time: Callable[[], None] | None = None) -> Evaluation:
        order = self._order(reply_order)
        return self._verifications_for_order(point, order, check_time)

    def _direction_for_order(self, point: Train, rank_cap: int,
                            order: tuple[ObservationParty, ...],
                            check_time: Callable[[], None] | None = None,
                            rounding_tolerance: float = 1e-12) -> Train:
        terms = []
        for party in order:
            contribution = party.fit(point, check_time)
            terms.extend(contribution.terms)
        terms.sort(key=lambda term: canonical_id_key(term.observation_id))
        return canonical_direction([term.train for term in terms],
                                   record_count=len(terms), rank_cap=rank_cap,
                                   rounding_tolerance=rounding_tolerance)

    def collect_fit_direction(self, point: Train, evaluation: Evaluation,
                               rank_cap: int,
                               reply_order: Sequence[Hashable | int] | None = None,
                               check_time: Callable[[], None] | None = None,
                               rounding_tolerance: float = 1e-12) -> Train:
        order = self._order(reply_order)
        return self._direction_for_order(point, rank_cap, order, check_time,
                                        rounding_tolerance)

    def query_derivative(self, result: FitResult | Train, coordinate: Sequence[int],
                         reply_order: Sequence[Hashable | int] | None = None,
                         check_time: Callable[[], None] | None = None) -> float:
        """Sum all parties' derivative contributions for one input element."""
        point = result.train if isinstance(result, FitResult) else result
        order = self._order(reply_order)
        contributions = [party.derivative(point, coordinate, check_time) for party in order]
        contributions.sort(key=lambda c: canonical_id_key(c.party_id))
        return fsum(contribution.derivative for contribution in contributions)

    def run(self, initial=None, *, rank_cap: int = 8, rounding_tolerance: float = 1e-12,
            max_iterations: int = 120, iterations: int | None = None, max_trials: int = 8,
            loss_threshold: float = 0.0, gradient_tolerance: float = 1e-10,
            time_limit: float | None = None, timeout: float | None = None,
            reply_order: Sequence[Hashable | int] | None = None,
            clock: Callable[[], float] = monotonic) -> FitResult:
        if iterations is not None:
            max_iterations = iterations
        if timeout is not None:
            time_limit = timeout
        _validate_options(rank_cap, max_iterations, max_trials, rounding_tolerance,
                          loss_threshold, gradient_tolerance, time_limit)
        from .controls import controls
        controls(len(self.operator.input_shape) - 1, rounding_tolerance, rank_cap, 1.0, False)
        initial_point = _prepare_initial(self.operator, initial, rank_cap, rounding_tolerance)
        order = self._order(reply_order)

        def verify(point: Train, check_time: Callable[[], None]) -> Evaluation:
            return self._verifications_for_order(point, order, check_time)

        def direction(point: Train, evaluation: Evaluation,
                      check_time: Callable[[], None]) -> Train:
            return self._direction_for_order(point, rank_cap, order, check_time,
                                              rounding_tolerance)

        return run_fit_loop(operator=self.operator, batch=self.batch,
                            initial=initial_point, rank_cap=rank_cap,
                            rounding_tolerance=rounding_tolerance,
                            max_iterations=max_iterations, max_trials=max_trials,
                            loss_threshold=loss_threshold,
                            gradient_tolerance=gradient_tolerance,
                            time_limit=time_limit, clock=clock,
                            verify=verify, direction=direction)


Aggregator = FederatedAggregator


def run_federated_fit(operator, shards: Sequence[Sequence], *,
                      party_ids: Sequence[Hashable] | None = None,
                      initial=None, rank_cap: int = 8, rounding_tolerance: float = 1e-12,
                      max_iterations: int = 120, iterations: int | None = None,
                      max_trials: int = 8,
                      loss_threshold: float = 0.0, gradient_tolerance: float = 1e-10,
                      time_limit: float | None = None, timeout: float | None = None,
                      reply_order: Sequence[Hashable | int] | None = None,
                      clock: Callable[[], float] = monotonic) -> FitResult:
    """Convenience entry: fit a batch split into ``shards`` (one per party)."""
    if iterations is not None:
        max_iterations = iterations
    if timeout is not None:
        time_limit = timeout
    shards = tuple(shards)
    if party_ids is None:
        party_ids = tuple(f'party-{i}' for i in range(len(shards)))
    if len(party_ids) != len(shards):
        raise ValueError('party_ids must match the number of shards')
    parties = [ObservationParty(pid, operator, records)
               for pid, records in zip(party_ids, shards, strict=True)]
    aggregator = FederatedAggregator(operator, parties)
    return aggregator.run(initial=initial, rank_cap=rank_cap,
                          rounding_tolerance=rounding_tolerance,
                          max_iterations=max_iterations, max_trials=max_trials,
                          loss_threshold=loss_threshold,
                          gradient_tolerance=gradient_tolerance,
                          time_limit=time_limit, reply_order=reply_order, clock=clock)


federated_fit_observations = run_federated_fit
