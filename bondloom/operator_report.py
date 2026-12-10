"""Compression reports for operator algebra retain physical axis metadata."""
from dataclasses import dataclass
from .operators import Operator
from .rounding import round_train


@dataclass(frozen=True, slots=True)
class OperatorCompression:
    operator: Operator
    compression: object

    @property
    def frobenius_budget_used(self):
        return self.compression.budget_used

    @property
    def target_met(self):
        return self.compression.target_met


def round_operator(operator, tolerance=0.0, rank_cap=32, relative=True):
    report = round_train(operator.train, tolerance, rank_cap, relative)
    return OperatorCompression(Operator(operator.output_shape, operator.input_shape, report.train), report)
