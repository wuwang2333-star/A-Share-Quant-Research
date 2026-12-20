"""通用交易规则摘录。日期和板块适配器仅接受本包的合成输入。"""
from dataclasses import asdict, dataclass
from datetime import datetime
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP
import math


class EvidenceRequired(ValueError):
    """An unsupported market/account fact must not become a plausible result."""


def day(value):
    """替换时间戳库，保留本例的无时区日期比较。"""
    return datetime.strptime(str(value), "%Y-%m-%d") if isinstance(value, str) else value


def board_for(security):
    """不含真实证券代码。测试名按前缀分配到模拟板块。"""
    board, sep, alias = security.partition("_")
    if not sep or not alias.isalpha() or board not in {"MAIN", "GEM", "STAR"}:
        raise EvidenceRequired("Use synthetic symbols only")
    return board


def money(value):
    return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def tick_price(value, *, side=None):
    if not math.isfinite(float(value)) or value <= 0:
        raise ValueError("Price must be finite and positive.")
    rounding = {"buy": ROUND_CEILING, "sell": ROUND_FLOOR, None: ROUND_HALF_UP}[side]
    return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=rounding))


@dataclass(frozen=True)
class QuantityRule:
    minimum: int
    increment: int
    maximum: int


def quantity_rule(security, trade_date):
    board = board_for(security)
    if board == "STAR":
        return QuantityRule(200, 1, 100000)
    if board == "GEM" and day(trade_date) >= day("2020-08-24"):
        return QuantityRule(100, 100, 300000)
    return QuantityRule(100, 100, 1000000)


def valid_order_quantity(quantity, side, rule, holding=0):
    if side not in {"buy", "sell"} or isinstance(quantity, bool) or int(quantity) != quantity or quantity <= 0:
        return False
    q = int(quantity)
    if q > rule.maximum:
        return False
    if side == "buy":
        return q >= rule.minimum and q % rule.increment == 0
    if q > holding:
        return False
    if rule.increment == 1:
        return q >= rule.minimum or q == holding
    # An odd residual must be sold as a whole, possibly with complete lots.
    return q % rule.increment == 0 or (holding % rule.increment > 0 and q % rule.increment == holding % rule.increment)


def round_order_quantity(requested, side, rule, holding=0):
    q = max(0, min(int(requested), rule.maximum))
    if side == "sell":
        q = min(q, holding)
        if q == holding:
            return q
        if rule.increment == 1:
            return q if q >= rule.minimum else 0
    q = q // rule.increment * rule.increment
    return q if q >= rule.minimum else 0


def normal_limit_fraction(security, trade_date, *, st=False):
    board = board_for(security)
    if board == "STAR":
        return .2
    if board == "GEM" and day(trade_date) >= day("2020-08-24"):
        return .2
    if st and day(trade_date) < day("2026-07-06"):
        return .05
    return .1


@dataclass(frozen=True)
class Fees:
    commission: float = 0.
    stamp_duty: float = 0.
    transfer: float = 0.
    broker_legacy_transfer: float = 0.

    def __post_init__(self):
        if any(not math.isfinite(v) or v < 0 for v in asdict(self).values()):
            raise ValueError("Fees must be finite nonnegative cash amounts.")

    @property
    def total(self):
        return money(sum(asdict(self).values()))

    def record(self):
        return {**asdict(self), "total": self.total}


def trade_fees(security, trade_date, side, quantity, price, *, commission_rate=.0002,
               minimum=5., legacy_face_value=None, legacy_broker_transfer_rate=None):
    board_for(security)
    if side not in {"buy", "sell"} or int(quantity) != quantity or quantity < 0:
        raise ValueError("Invalid executed quantity or side.")
    if quantity == 0:
        return Fees()
    if not math.isfinite(price) or price <= 0 or not 0 <= commission_rate <= .003 or minimum < 0:
        raise ValueError("Invalid price or commission policy.")
    date = day(trade_date)
    amount = Decimal(int(quantity)) * Decimal(str(price))
    commission = money(max(float(amount) * commission_rate, minimum))
    stamp = money(amount * Decimal("0.0005" if date >= day("2023-08-28") else "0.001")) if side == "sell" else 0.
    if date >= day("2015-08-01"):
        transfer = money(amount * Decimal("0.00001" if date >= day("2022-04-29") else "0.00002"))
        legacy = 0.
    elif security.endswith(".XSHE"):
        # Before the 2015 change this component was in exchange fees/commission.
        transfer = legacy = 0.
    else:
        if legacy_face_value is None or legacy_broker_transfer_rate is None:
            raise EvidenceRequired("Legacy Shanghai transfer fee needs verified par value and broker component.")
        if legacy_face_value <= 0 or legacy_broker_transfer_rate < 0:
            raise ValueError("Invalid legacy fee facts.")
        rate = .0003 if date >= day("2012-09-01") else (.000375 if date >= day("2012-06-01") else .0005)
        face = Decimal(int(quantity)) * Decimal(str(legacy_face_value))
        transfer = money(face * Decimal(str(rate)))
        legacy = money(face * Decimal(str(legacy_broker_transfer_rate)))
    return Fees(commission, stamp, transfer, legacy)
