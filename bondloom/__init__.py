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
from .operator_algebra import adjoint, apply_operator, combine_operators, compose_operators
from .operator_dense import from_matrix, operator_entry, to_matrix
from .operator_report import round_operator
from .operators import Operator, diagonal_operator, identity_operator, separable_operator
