"""Standard-library examples of attribution, ranking and resampling metrics."""
from math import expm1, fsum, isfinite, log1p
from random import Random
from statistics import correlation, fmean


def midranks(vector):
    """Ascending average ranks of finite numbers, including ties."""
    if not all(isfinite(x) for x in vector):
        raise ValueError("invalid value")
    order = sorted(range(len(vector)), key=vector.__getitem__)
    result = [0.] * len(vector)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and vector[order[i]] == vector[order[j]]:
            j += 1
        for pos in order[i:j]:
            result[pos] = (i + j + 1) / 2
        i = j
    return result


def evaluate(rank, outcomes, k):
    """Archive convention. Rank 1 is best. Zero marks padding. Missing labels stay missing."""
    live = [r for r in rank if r > 0]
    if (sorted(live) != list(range(1, len(live)+1)) or
            any(type(r) is not int or r < 0 for r in rank) or k < 1):
        raise ValueError("expected ordinal ranks")
    pairs = [(r, y) for r, y in zip(rank, outcomes, strict=True)
             if r and y is not None and isfinite(y)]
    head = [y for r, y in pairs if r <= k]
    if len(pairs) < 2 or not head:
        raise ValueError("no valid comparison")
    x = midranks([-r for r, _ in pairs])
    y = [v for _, v in pairs]
    ic = 0. if max(y) == min(y) else correlation(x, midranks(y))
    return ic, 10000 * (fmean(head) - fmean(y)), len(head)


def contribution(mark, prior, buys, sells, fees, dividend):
    """Single security in currency units. Use recognition day for dividends."""
    if not all(isfinite(v) and v >= 0 for v in (mark, prior, buys, sells, fees, dividend)):
        raise ValueError("expected nonnegative amounts")
    return fsum((mark, -prior, -buys, sells, -fees, dividend))


def route_summary(weights):
    """Effective expert count and one-way movement of daily average weights."""
    if not weights or not weights[0]:
        raise ValueError("empty")
    rows = []
    for vec in weights:
        if len(vec) != len(weights[0]) or not all(isfinite(v) and v >= 0 for v in vec):
            raise ValueError("invalid routing")
        mass = fsum(vec)
        if abs(mass-1) > 3e-6:
            raise ValueError("invalid mass")
        rows.append([w / mass for w in vec])
    effective = [1 / fsum(w*w for w in row) for row in rows]
    changes = [.5 * fsum(abs(a-b) for a, b in zip(x, y)) for x, y in zip(rows, rows[1:])]
    return effective, changes


def paired_gaps(a, b, *, width, repeats, seed):
    """Illustration, daily decimal returns. Output A minus B in annual percentage points.

    Uses Python's RNG. Matching the production random stream is outside this example.
    """
    n = len(a)
    if len(b) != n or not 1 <= width <= n or repeats < 1:
        raise ValueError("size mismatch")
    if not all(isfinite(x) and x > -1. for values in (a, b) for x in values):
        raise ValueError("invalid return")
    ra, rb = [list(map(log1p, x)) for x in (a, b)]
    rng = Random(seed)
    def gap(ids):
        def annual(v):
            return expm1(252 * fmean(v[i] for i in ids))
        return 100 * (annual(ra) - annual(rb))
    samples = []
    for _ in range(repeats):
        ids = []
        while len(ids) < n:
            first = rng.randrange(n)
            ids.extend((first+i) % n for i in range(min(width, n-len(ids))))
        samples.append(gap(ids))
    return gap(range(n)), samples
