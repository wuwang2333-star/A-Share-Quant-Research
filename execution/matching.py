"""盘前预留和开盘撮合。显式传入合成冲击、流动性假设。"""
from dataclasses import dataclass, asdict, replace
import math
from .rules import (EvidenceRequired, day, money, quantity_rule, round_order_quantity,
                    tick_price, trade_fees, valid_order_quantity)


@dataclass(frozen=True)
class Order:
    order_id: str
    security: str
    signal_date: str
    execution_date: str
    side: str
    quantity: int
    limit_price: float
    priority: int = 0
    legacy_face_value: float | None = None
    legacy_broker_transfer_rate: float | None = None


@dataclass(frozen=True)
class OpeningBar:
    open: float
    limit_up: float
    limit_down: float
    adv20_yuan: float
    live: bool = True
    suspended: bool = False
    daily_volume: float = 1.
    # Supplied by the data adapter only when an independently verified special
    # listing/relisting rule genuinely removes price limits for this date.
    verified_no_limit: bool = False
    risk_warning: bool = False


@dataclass(frozen=True)
class Scenario:
    slippage_bps: float = 0.
    reject_either_limit_open: bool = False
    capacity_fraction: float = 1.


def fees_for(order, date, quantity, price):
    return trade_fees(order.security, date, order.side, quantity, price,
                      legacy_face_value=order.legacy_face_value,
                      legacy_broker_transfer_rate=order.legacy_broker_transfer_rate)


def prefund_orders(account, orders, bars=None):
    """Reservations are fixed before any fills, including before sell proceeds.

    A limit order reserves its worst permitted buy price and cash fees. The
    requested/sent quantities remain distinct in the returned audit record.
    """
    ids = [x.order_id for x in orders]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate submitted order IDs.")
    cash = min(account.auction_cash, max(0., account.cash - account.tax_provision()))
    admitted, reservations, risk_reserved = [], {}, {}
    previous_session = account.calendar[account.calendar.get_loc(account.date) - 1] if account.calendar.get_loc(account.date) else None
    for order in sorted(orders, key=lambda x: (x.priority, x.security, x.order_id)):
        if day(order.execution_date) != account.date or day(order.signal_date) != previous_session:
            raise ValueError("Order must be frozen on the preceding exchange session.")
        if not math.isfinite(order.limit_price) or order.limit_price <= 0 or abs(tick_price(order.limit_price) - order.limit_price) > 1e-7:
            raise ValueError("Order limit must be a valid A-share price tick.")
        rule = quantity_rule(order.security, account.date)
        if not valid_order_quantity(order.quantity, order.side, rule, account.quantity(order.security)):
            reservations[order.order_id] = {"sent_quantity": 0, "reservation": 0., "submission_reason": "invalid_order_quantity"}
            continue
        q = order.quantity
        risk_reduced = False
        if order.side == "buy" and bars and order.security in bars and bars[order.security].risk_warning:
            earliest_supported = day("2013-01-04") if order.security.endswith(".XSHG") else day("2020-12-31")
            if account.date < earliest_supported and q + risk_reserved.get(order.security, 0) > 500000:
                raise EvidenceRequired("Earlier risk-warning daily purchase cap requires its date-specific source.")
            already = sum(x["quantity"] for x in account.fills[account._day_fill_start:]
                          if x["security"] == order.security and x["side"] == "buy")
            remaining = max(0, 500000 - already - risk_reserved.get(order.security, 0))
            q = round_order_quantity(min(q, remaining), "buy", rule)
            risk_reduced = q < order.quantity
        if order.side == "buy":
            # Binary search the worst-price cash requirement, then round the
            # submitted order (actual partial fills need not be whole lots).
            lo, hi = 0, q
            while lo < hi:
                mid = (lo + hi + 1) // 2
                cost = money(mid * order.limit_price) + fees_for(order, account.date, mid, order.limit_price).total
                if cost <= cash + 1e-7:
                    lo = mid
                else:
                    hi = mid - 1
            q = round_order_quantity(lo, "buy", rule)
            reserved = money(q * order.limit_price) + fees_for(order, account.date, q, order.limit_price).total
            cash = money(cash - reserved)
        else:
            reserved = 0.
        if order.side == "buy" and bars and order.security in bars and bars[order.security].risk_warning:
            risk_reserved[order.security] = risk_reserved.get(order.security, 0) + q
        reservations[order.order_id] = {"sent_quantity": q, "reservation": reserved,
                                        "submission_reason": "accepted" if q == order.quantity else
                                        ("risk_warning_daily_buy_quantity_cap" if risk_reduced else "prefunding_reduced")}
        if q:
            admitted.append(replace(order, quantity=q))
    return admitted, reservations


def execute_open(account, orders, bars, *, scenario=None):
    scenario = scenario or Scenario()
    if scenario.slippage_bps < 0 or scenario.capacity_fraction < 0:
        raise ValueError("Negative execution assumptions.")
    sent, reservations = prefund_orders(account, orders, bars)
    by_id = {x.order_id: x for x in sent}
    consumed, outcomes = {}, []
    # Prefunding makes processing order independent of access to sales cash.
    for requested in sorted(orders, key=lambda x: (x.priority, x.security, x.order_id)):
        reservation = reservations[requested.order_id]
        order = by_id.get(requested.order_id)
        outcome = {**asdict(requested), "requested_quantity": requested.quantity, **reservation,
                   "filled_quantity": 0, "cancelled_quantity": requested.quantity,
                   "fill_price": None, "notional": 0., "cash_fee": 0.,
                   "opening_capacity_observed": False, "fill_model": "daily_open_proxy"}
        reason = reservation["submission_reason"]
        if order is None:
            outcome["reason"] = reason
            outcomes.append(outcome)
            continue
        bar = bars.get(order.security)
        if bar is None:
            reason = "missing_execution_quote"
        elif not bar.live:
            reason = "not_listed_live"
        elif bar.suspended:
            reason = "suspended"
        elif not math.isfinite(bar.daily_volume) or bar.daily_volume <= 0:
            reason = "ex_post_zero_or_unknown_daily_volume"
        elif not math.isfinite(bar.open) or bar.open <= 0:
            reason = "invalid_open"
        elif not math.isfinite(bar.adv20_yuan) or bar.adv20_yuan <= 0:
            reason = "missing_or_zero_preceding_ADV20"
        elif not bar.verified_no_limit and not (math.isfinite(bar.limit_down) and math.isfinite(bar.limit_up)
                                               and 0 < bar.limit_down < bar.limit_up):
            reason = "missing_verified_price_band"
        elif not bar.verified_no_limit and not bar.limit_down - 1e-7 <= bar.open <= bar.limit_up + 1e-7:
            reason = "open_outside_verified_price_band"
        elif not bar.verified_no_limit and not bar.limit_down - 1e-7 <= order.limit_price <= bar.limit_up + 1e-7:
            reason = "submitted_limit_outside_verified_price_band"
        else:
            upper = not bar.verified_no_limit and bar.open >= bar.limit_up - 1e-7
            lower = not bar.verified_no_limit and bar.open <= bar.limit_down + 1e-7
            if (order.side == "buy" and upper) or (order.side == "sell" and lower):
                reason = "limit_queue_not_observable"
            elif scenario.reject_either_limit_open and (upper or lower):
                reason = "conservative_any_limit_open"
            else:
                direction = 1 if order.side == "buy" else -1
                price = tick_price(bar.open * (1 + direction * scenario.slippage_bps / 10000), side=order.side)
                if (order.side == "buy" and price > order.limit_price + 1e-7) or (order.side == "sell" and price < order.limit_price - 1e-7):
                    reason = "frozen_limit_not_marketable"
                elif not bar.verified_no_limit and not bar.limit_down - 1e-7 <= price <= bar.limit_up + 1e-7:
                    reason = "slippage_price_outside_band"
                else:
                    cap = max(0., bar.adv20_yuan * scenario.capacity_fraction - consumed.get(order.security, 0.))
                    q = min(order.quantity, int(math.floor((cap + 1e-8) / price)))
                    if order.side == "sell":
                        q = min(q, account.sellable(order.security))
                    if q:
                        fees = fees_for(order, account.date, q, price)
                        if order.side == "buy":
                            account.buy(order.security, q, price, fees, order.order_id)
                        else:
                            account.sell(order.security, q, price, fees, order.order_id)
                        notional = money(q * price)
                        consumed[order.security] = consumed.get(order.security, 0.) + notional
                        outcome.update(filled_quantity=q, cancelled_quantity=requested.quantity - q,
                                       fill_price=price, notional=notional, cash_fee=fees.total,
                                       fees=fees.record(), slippage_yuan_vs_open=money(q * abs(price - bar.open)))
                        reason = "filled" if q == requested.quantity else "partial_fill_remainder_cancelled"
                    elif order.side == "sell" and not account.sellable(order.security):
                        reason = "T_plus_1_or_registration_frozen"
                    else:
                        reason = "capacity_below_one_share"
        outcome["reason"] = reason
        outcomes.append(outcome)
    return outcomes
