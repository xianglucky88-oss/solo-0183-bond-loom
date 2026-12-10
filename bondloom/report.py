"""Truncation accounting follows original axis order."""
from dataclasses import dataclass
from math import hypot

@dataclass(frozen=True, slots=True)
class Cut:
    axis: int
    rank: int
    tail_norm: float
    capped: bool

@dataclass(frozen=True, slots=True)
class Compression:
    train: object
    cuts: tuple[Cut, ...]
    tolerance: float

    @property
    def budget_used(self):
        return hypot(*(cut.tail_norm for cut in self.cuts))

    @property
    def target_met(self):
        return self.budget_used <= self.tolerance
