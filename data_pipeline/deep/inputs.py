"""特征变换与生效日的标量实现。相关源码片段见 SOURCE.md。"""
from bisect import bisect_right
from dataclasses import dataclass
from datetime import date
from math import isfinite
from statistics import median, stdev


@dataclass(frozen=True)
class Close:
    price: float
    multiplier: float = 1.0
    traded: bool = True
    live: bool = True
    broken_link: bool = False


def one_day(rows, t):
    """合成样本中的交易状态由调用者提供。倍率在生效日计入。"""
    if not 0 <= t < len(rows):
        raise IndexError(t)
    if t == 0:
        return None
    a, b = rows[t-1], rows[t]
    if not (a.live and b.live and b.traded and not b.broken_link):
        return None
    if not all(isfinite(v) and v > 0 for v in (a.price, b.price, b.multiplier)):
        return None
    return b.price * b.multiplier / a.price - 1


def trailing_volatility(rows, t):
    """20 个日收益的样本标准差。演示只支持一段连续上市历史。"""
    if not 0 <= t < len(rows):
        raise IndexError(t)
    if not rows[t].live or sum(r.live for r in rows[:t+1]) < 21:
        return None
    values = [one_day(rows, i) for i in range(t-19, t+1)]
    observed = [v for v in values if v is not None]
    return stdev(observed) if len(observed) >= 16 else None


@dataclass(frozen=True)
class Observation:
    raw: float
    member: bool = True
    live: bool = True
    suspended: bool = False
    invalid: bool = False


def robust_cross_section(rows, minimum_pool=50):
    """一日一列。保留原始的拟合掩码和输出掩码差别。"""
    if minimum_pool < 1:
        raise ValueError("Invalid minimum pool")
    sample = [r.raw for r in rows if r.member and r.live and not r.suspended
              and isfinite(r.raw)]
    if len(sample) < minimum_pool:
        return [(0., False)] * len(rows)
    center = median(sample)
    scale = 1.4826 * median(abs(v - center) for v in sample)
    if not isfinite(scale) or scale <= 0:
        return [(0., False)] * len(rows)
    return [(max(-5., min(5., (r.raw-center)/scale)), True)
            if isfinite(r.raw) and not r.invalid else (0., False) for r in rows]


@dataclass(frozen=True)
class Statement:
    period_end: date
    released: date
    value: float | None
    adjusted: bool = False


def statement_asof(rows, period_end, signal, max_age=550):
    """单报表期的合成版本回放。未计算财务比率。"""
    if not 0 <= (signal - period_end).days <= max_age:
        return None
    seen, releases = set(), {}
    for r in rows:
        if r.period_end != period_end or not period_end <= r.released < signal:
            continue
        key = r.released, r.adjusted
        if key in seen:
            raise ValueError("Duplicate vintage")
        seen.add(key)
        if not r.adjusted or r.released not in releases:
            releases[r.released] = r.value
    return releases[max(releases)] if releases else None


def monthly_asof(releases, signal):
    """键为已核实的生效交易日。缺失的新一期有意遮蔽上一期。"""
    days = [d for d, _ in releases]
    if any(a >= b for a, b in zip(days, days[1:])):
        raise ValueError("Release days must be strictly increasing")
    pos = bisect_right(days, signal) - 1
    return releases[pos][1] if pos >= 0 else None


def auxiliary_percentile(rows, signal, score):
    """rows 是 (校准信号日, 标签成熟日, 历史预测值)，已去除质量无效行。"""
    start = date(signal.year, 1, 1)
    values = sorted(p for d, end, p in rows
                    if d.year == signal.year - 1 and d < end < start)
    if not values or not all(map(isfinite, values + [score])):
        raise ValueError("No valid reference sample")
    return bisect_right(values, score) / len(values)
