"""One regression head, after unit conversion. No production constants."""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from statistics import fmean


@dataclass(frozen=True)
class Observation:
    day: int
    known: int
    peer: int
    prediction: float
    outcome: float


def fit_slope(rows, *, first_day, first_use, peer_relative, prior, penalty):
    """Fit on mature calibration rows only. Average moments by date, then shrink.

    In the adapted version the caller supplies the regularization settings.
    Invalid labels are removed before passing the rows to this function.
    """
    if not (isfinite(prior) and isfinite(penalty) and penalty > 0):
        raise ValueError("Invalid regularization")
    groups = defaultdict(list)
    for row in rows:
        if not first_day <= row.day < row.known < first_use:
            raise ValueError("Observation outside calibration boundary")
        if not (isfinite(row.prediction) and isfinite(row.outcome)):
            raise ValueError("Expected prefiltered observations")
        groups[row.day, row.peer if peer_relative else None].append(row)
    if not groups:
        raise ValueError("No eligible calibration rows")
    daily = defaultdict(list)
    for (day, _), members in groups.items():
        mx = fmean(r.prediction for r in members)
        my = fmean(r.outcome for r in members)
        daily[day].extend((r.prediction - mx, r.outcome - my) for r in members)
    var = fmean(fmean(x * x for x, y in pairs) for pairs in daily.values())
    cov = fmean(fmean(x * y for x, y in pairs) for pairs in daily.values())
    return (cov + prior * penalty) / (var + penalty)


def binary_probabilities(logits, fits, *, cap):
    """Apply two fitted (mean, deviation, intercept, slope) tuples independently."""
    from math import exp

    if len(logits) != 2 or len(fits) != 2 or not 0 < cap <= 1:
        raise ValueError("Expected two logits, two calibrators and a valid cap")
    probabilities = []
    for z, (mean, sd, intercept, slope) in zip(logits, fits):
        if sd <= 0 or not all(map(isfinite, (z, mean, sd, intercept, slope))):
            raise ValueError("Invalid calibration input")
        a = intercept + slope * ((z - mean) / sd)
        e = exp(-abs(a))
        probabilities.append(1 / (1 + e) if a >= 0 else e / (1 + e))
    divisor = max(1.0, sum(probabilities) / cap)
    return tuple(p / divisor for p in probabilities)
