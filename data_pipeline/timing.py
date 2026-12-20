"""交易日、样本切分与收益标签的标准库实现。输入均由调用方提供。"""
from dataclasses import dataclass
from datetime import date
from math import isfinite, prod
from typing import Sequence

from .source_excerpt import timing_ok


def _calendar(sessions: Sequence[str]) -> tuple[str, ...]:
    days = tuple(sessions)
    if not days or any(date.fromisoformat(s).isoformat() != s for s in days):
        raise ValueError("Expected ISO sessions")
    if any(a >= b for a, b in zip(days, days[1:])):
        raise ValueError("Sessions must be strictly increasing")
    return days


def check_pair(sessions, signal, execution, fit_cutoffs, required):
    """额外检查必需的证据类别、日期格式及相邻交易日，再调用原始年份检查。"""
    days = _calendar(sessions)
    if not required or set(fit_cutoffs) != set(required):
        raise ValueError("Wrong cutoff fields")
    cutoffs = list(fit_cutoffs.values())
    for cutoff in cutoffs:
        _calendar([cutoff])
    if (signal, execution) not in zip(days, days[1:]):
        raise ValueError("Expected next session")
    if not timing_ok(signal, execution, cutoffs):
        raise ValueError("Fit crosses the audit boundary")


@dataclass(frozen=True)
class Split:
    train: tuple[str, ...]
    purged: tuple[str, ...]
    calibration: tuple[str, ...]
    immature: tuple[str, ...]


def split(sessions, before, horizon, calibration_size):
    """在截止日前划分训练、隔离、校准和标签未成熟的日期。"""
    if horizon <= 0 or calibration_size <= 0:
        raise ValueError("Lengths must be positive")
    days = _calendar(sessions)
    _calendar([before])
    past = tuple(d for d in days if d < before)
    lag = horizon + 1
    dates, exits = past[:-lag], past[lag:]
    if len(dates) <= calibration_size + lag:
        raise ValueError("No training examples after purging")
    cal = dates[-calibration_size:]
    train = tuple(d for d, exit_day in zip(dates, exits) if exit_day < cal[0])
    return Split(train, dates[len(train):-calibration_size], cal, past[-lag:])


@dataclass(frozen=True)
class Quote:
    opening: float
    multiplier: float = 1.0
    suspended: bool = False
    live: bool = True
    bad_link: bool = False
    market_valid: bool = True


def gross_label(quotes: Sequence[Quote], signal_index: int, horizon: int):
    """单资产的监督标签。序列末行视为已收盘。未成熟或不可靠时返回 None。"""
    if not 0 <= signal_index < len(quotes) or horizon <= 0:
        raise ValueError("Invalid signal or horizon")
    entry = signal_index + 1
    exit_ = entry + horizon
    if exit_ >= len(quotes):
        return None
    for q in (quotes[entry], quotes[exit_]):
        if not (q.live and not q.suspended and q.market_valid
                and isfinite(q.opening) and q.opening > 0):
            return None
    changes = quotes[entry + 1:exit_ + 1]
    if any(q.bad_link or not isfinite(q.multiplier) or q.multiplier <= 0 for q in changes):
        return None
    value = quotes[exit_].opening / quotes[entry].opening * prod(q.multiplier for q in changes) - 1
    if not isfinite(value):
        raise ValueError("Nonfinite gross label")
    return value


def known_events(m, day, nxt):
    """原始 sealed 的事件过滤语句，新增独立的函数接口。"""
    known=[p for p in m.ex.get(nxt,[]) if p['known_date']<=day and p['record_date']<=day]
    return known
