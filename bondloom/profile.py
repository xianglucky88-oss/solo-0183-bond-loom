"""Compare compression options in the coordinates of the same input."""
from .decompose import compress
from .diagnostics import audit

def rank_profile(tensor, caps, tolerance):
    return tuple((cap, quality.target_met, audit(tensor, quality))
                 for cap in caps for quality in (compress(tensor, tolerance, cap),))
