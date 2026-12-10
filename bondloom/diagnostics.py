"""Compare dense residual evidence with the truncation report."""
from math import hypot
from .materialize import materialize
from .orthogonality import orthogonality

def audit(tensor, compression):
    reconstructed = materialize(compression.train, len(tensor.values))
    if tensor.shape != reconstructed.shape:
        raise ValueError('mismatched audit axes')
    error = hypot(*(a - b for a, b in zip(tensor.values, reconstructed.values, strict=True)))
    return {'ranks': compression.train.ranks, 'entries': compression.train.storage,
            'measured_error': error, 'discarded_norm': compression.budget_used,
            'left_orthogonality': tuple(orthogonality(c) for c in compression.train.cores[:-1])}
