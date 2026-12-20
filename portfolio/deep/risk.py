"""将已给定权重的风险计算改写为标准库单日检查。信号和权重生成在包外。"""
from dataclasses import dataclass
from math import fsum, isfinite, sqrt
from statistics import stdev


@dataclass(frozen=True)
class BasketRisk:
    projected: tuple[float, ...]
    annual: float
    blank_rows: int


def risk(history, weights, *, short, floor):
    """改写自 strategy12.trailing_risk。缺失行计数是新增的诊断字段。"""
    if not weights or not all(isfinite(w) and w >= 0 for w in weights):
        raise ValueError("invalid weights")
    if fsum(weights) > 1 + 1e-9 or not 2 <= short <= len(history):
        raise ValueError("invalid exposure or window")
    if not isfinite(floor) or floor < 0:
        raise ValueError("invalid floor")
    blank = 0
    series = []
    for row in history:
        # 与原版一样，替代值来自整行，包括零权重的候选项。
        known = [v for v in row if isfinite(v)]
        blank += not known
        proxy = fsum(known) / max(len(known), 1)
        series.append(fsum(w * (v if isfinite(v) else proxy)
                           for w, v in zip(weights, row, strict=True)))
    measured = max(stdev(series[-short:]), stdev(series)) * sqrt(252)
    return BasketRisk(tuple(series), max(measured, floor * fsum(weights)), blank)


@dataclass(frozen=True)
class Snapshot:
    before: BasketRisk
    scale: float
    forecast: float
    submitted_target: BasketRisk
    held: BasketRisk


def compare(history, *, full, target, held, limit, short, floor):
    """对三份**外给**向量重估风险，未推断它们之间的专有变换。"""
    if not isfinite(limit) or limit < 0:
        raise ValueError("invalid risk limit")
    kwargs = dict(short=short, floor=floor)
    before = risk(history, full, **kwargs)
    scale = min(1., limit / before.annual) if limit and before.annual else 1.
    return Snapshot(before, scale, before.annual * scale,
                    risk(history, target, **kwargs), risk(history, held, **kwargs))


def close_state(nav, *, cash, provision, recent):
    """截至信号日的全期回撤、局部回撤、可用现金比例。改写自 engine12.World.run。"""
    if not nav or recent < 1 or not all(isfinite(x) and x > 0 for x in nav):
        raise ValueError("invalid NAV history")
    if not all(isfinite(x) and x >= 0 for x in (cash, provision)):
        raise ValueError("invalid cash or tax reserve")
    last = nav[-1]
    return 1 - last / max(nav), 1 - last / max(nav[-recent:]), max(0, cash - provision) / last
