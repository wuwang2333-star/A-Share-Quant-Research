"""Validate supplied weights independently of the classifier and allocation model."""
from collections import defaultdict
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Line:
    name: str
    group: str
    held: float
    target: float
    can_add: bool


def validate(lines, *, single, sector):
    """Scalar analogue of selected target checks in ORIGINAL.md, plus input validation.

    Group headroom assumes none of the contemplated sales have executed.
    Higher existing exposure may be retained. Never increase it further.
    """
    if not 0 < single <= 1 or not 0 < sector <= 1:
        raise ValueError("Invalid limits")
    rows = tuple(lines)
    if len({x.name for x in rows}) != len(rows):
        raise ValueError("Duplicate name")
    before, worst = defaultdict(float), defaultdict(float)
    for x in rows:
        if not all(isfinite(w) and 0 <= w <= 1 for w in (x.held, x.target)):
            raise ValueError("Invalid weight")
        if x.target > max(x.held, single) + 1e-9:
            raise ValueError("Single name cap")
        if x.target > x.held + 1e-10 and not x.can_add:
            raise ValueError("Ineligible addition")
        before[x.group] += x.held
        worst[x.group] += max(x.held, x.target)
    if sum(x.target for x in rows) > 1 + 1e-9 or sum(before.values()) > 1 + 1e-9:
        raise ValueError("Account exposure")
    for group, weight in worst.items():
        if weight > max(sector, before[group]) + 1e-10:
            raise ValueError("Sector cap before sale")
    return dict(worst)
