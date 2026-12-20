"""从外部目标到初始意向单。缺少私有的后续买卖预算与优先级调整。"""
import math
from dataclasses import replace
from .matching import Order, fees_for
from .rules import (EvidenceRequired, day, money, quantity_rule, round_order_quantity,
                    normal_limit_fraction, tick_price)


def expected_inventory(account, execution_date):
    """Known share credits and lot availability on the intended execution day."""
    execution_date = day(execution_date)
    quantities, sellable = {}, {}
    for lot in account.lots:
        if not lot.quantity:
            continue
        quantities[lot.security] = quantities.get(lot.security, 0) + lot.quantity
        if lot.delivered and lot.available_date <= execution_date:
            sellable[lot.security] = sellable.get(lot.security, 0) + lot.quantity
    for claim in getattr(account, "share_claims", []):
        if claim.credited or claim.ex_date > execution_date:
            continue
        exact = claim.record_quantity * (claim.ratio - 1)
        extra = exact.numerator // exact.denominator
        quantities[claim.security] = quantities.get(claim.security, 0) + extra
        if claim.available_date <= execution_date:
            sellable[claim.security] = sellable.get(claim.security, 0) + extra
    return quantities, sellable


def _buy_cost(order, date, quantity):
    if not quantity:
        return 0.
    return money(quantity * order.limit_price) + fees_for(order, date, quantity, order.limit_price).total


def fair_buy_quantities(orders, cash, date):
    """Common cash scale, legal lots, then deterministic fractional-shortfall fill.

    Scaling is independent of list order and only changes buys. A final
    remainder pass cannot allocate more than the original requested quantity.
    """
    buys = sorted((o for o in orders if o.side == "buy"), key=lambda o: o.security)
    cash = max(0., float(cash))
    if not math.isfinite(cash):
        raise ValueError("Nonfinite available cash")
    if len({o.security for o in buys}) != len(buys):
        raise ValueError("One net order per security is required")
    if not buys:
        return {}, 0.
    rules = {o.order_id: quantity_rule(o.security, date) for o in buys}
    def at(scale):
        q = {o.order_id: round_order_quantity(int(o.quantity * scale + 1e-9), "buy", rules[o.order_id])
             for o in buys}
        return q, sum(_buy_cost(o, date, q[o.order_id]) for o in buys)
    quantities, total = at(1.)
    if total <= cash + 1e-7:
        return quantities, float(total)
    lo, hi = 0., min(1., cash / total) if total else 1.
    quantities, total = at(hi)
    if total > cash + 1e-7:
        for _ in range(34):
            mid = (lo + hi) / 2
            q, amount = at(mid)
            if amount <= cash + 1e-7:
                lo, quantities, total = mid, q, amount
            else:
                hi = mid
    # At a proportional solution at most one lot per name was rounded away.
    # Refill by relative remaining request, not input index or processing order.
    for _ in range(len(buys) * 2):
        choices = []
        for order in buys:
            old = quantities[order.order_id]
            rule = rules[order.order_id]
            new = rule.minimum if not old else old + rule.increment
            if new > order.quantity:
                continue
            incremental = _buy_cost(order, date, new) - _buy_cost(order, date, old)
            if total + incremental <= cash + 1e-7:
                choices.append((-(order.quantity - old) / order.quantity,
                                order.security, order, new, incremental))
        if not choices:
            break
        _, _, order, new, incremental = min(choices, key=lambda x: x[:2])
        quantities[order.order_id] = new
        total += incremental
    if total > cash + 1e-6:
        raise AssertionError("Proportional buy allocation exceeded cash")
    return quantities, float(total)


def orders_from_targets(account, targets, signal_prices, execution_date, *,
                        candidates, buy_allowed=None, known_ex_references=None,
                        known_ex_holdings=None, st_asof=None, buy_notional_cap=None,
                        run_id="demo", **ignored):
    """Size both candidate targets and risk-reducing targets for existing holdings."""
    if day(execution_date) != account.next_session():
        raise ValueError("Orders execute on the next actual session")
    candidates = set(candidates)
    # 适配器省略固定候选池规模断言，支持不同长度的合成名单。
    targets = {str(s): 0. if abs(float(w)) < 1e-12 else float(w) for s, w in targets.items()}
    if any(not math.isfinite(w) or w < 0 or w > 1 + 1e-9 for w in targets.values()):
        raise ValueError("Invalid long-only target")
    # A policy may include unavoidable external floors; they never create buys.
    nav = float(account.nav()["NAV"])
    if not math.isfinite(nav) or nav <= 0:
        raise ValueError("Positive NAV is required")
    refs, st = known_ex_references or {}, st_asof or {}
    projected, sellable = expected_inventory(account, execution_date)
    current_inventory = {}
    for lot in account.lots:
        current_inventory[lot.security] = current_inventory.get(lot.security, 0) + lot.quantity
    if known_ex_holdings:
        for s, q in known_ex_holdings.items():
            if projected.get(s, current_inventory.get(s, 0)) != q:
                raise EvidenceRequired("Corporate-action projected inventory is inconsistent")
    if set(targets) - candidates - set(current_inventory):
        raise ValueError("Target outside both the candidate list and owned securities")
    adjustable_names = candidates | (set(current_inventory) & set(targets))
    allowed = candidates if buy_allowed is None else candidates & set(buy_allowed)
    names = sorted(set(targets) | set(projected) | candidates)
    # The network acts in the current-close asset coordinate. A known split
    # with delayed delivery can introduce a different next-open frozen floor.
    # Mechanically reproject only discretionary candidate value, preserving
    # external exit intent and the existing ownership ledger.
    projections = {}
    for s in names:
        reference = refs.get(s, signal_prices.get(s, account.price.get(s)))
        current = int(projected.get(s, current_inventory.get(s, 0)))
        available = int(min(current, sellable.get(s, 0)))
        if reference is None or not math.isfinite(reference) or reference <= 0:
            # A missing execution sizing reference cannot make held value free.
            carry = account.price.get(s, 0.)
            frozen_value = current_inventory.get(s, 0) * carry
            projections[s] = (frozen_value, frozen_value)
            continue
        frozen_value = (current - available) * reference
        desired_value = max(frozen_value, nav * targets.get(s, 0.)) if s in adjustable_names else frozen_value
        if s not in allowed:
            desired_value = min(desired_value, current * reference)
        projections[s] = (frozen_value, desired_value)
    frozen_total = sum(v[0] for v in projections.values())
    desired_total = sum(v[1] for v in projections.values())
    values = account.nav()
    other_assets = float(values.get("dividend_receivable", 0.) + values.get("recovery_claim_value", 0.))
    equity_budget = nav - other_assets
    if sum(targets.values()) > 1 + 1e-6 and frozen_total <= equity_budget + .005:
        raise ValueError("Discretionary target above net asset value")
    projection_infeasible = frozen_total > equity_budget + .005
    adjustable = max(0., desired_total - frozen_total)
    projection_scale = min(1., max(0., equity_budget - frozen_total) / adjustable) if adjustable else 1.
    if projection_infeasible:
        projection_scale = 0.
    projected_values = {s: floor + projection_scale * (value - floor)
                        for s, (floor, value) in projections.items()}
    proposed, diagnostics = [], []
    total_intent = 0.
    for s in names:
        reference = refs.get(s, signal_prices.get(s, account.price.get(s)))
        current = int(projected.get(s, current_inventory.get(s, 0)))
        available = int(min(current, sellable.get(s, 0)))
        frozen = current - available
        requested_weight = targets.get(s, 0.) if s in adjustable_names else 0.
        item = {"date": str(account.date.date()), "execution_date": str(day(execution_date).date()),
                "security": s, "candidate": s in candidates, "buy_allowed": s in allowed,
                "target_weight": requested_weight, "current_quantity": current_inventory.get(s, 0),
                "projected_quantity": current, "expected_sellable_quantity": available,
                "frozen_quantity": frozen, "submitted_quantity": 0, "turnover_scale": 1.,
                "exit_required": s not in candidates and requested_weight == 0 and current > 0,
                "sizing_reference": "verified_known_ex_reference" if s in refs else "signal_close",
                "pre_execution_projection_value": projections[s][1],
                "post_execution_projection_value": projected_values[s],
                "execution_projection_scale": projection_scale,
                "execution_projection_infeasible": projection_infeasible,
                "execution_projection_reason": ("known_execution_frozen_floor" if projection_scale < 1 else "not_needed"),
                "execution_positive_claims_budget_yuan": other_assets,
                "reason": "no_difference"}
        if reference is None or not math.isfinite(reference) or reference <= 0:
            item.update(reason="missing_signal_reference", desired_quantity=current, raw_difference=0)
            diagnostics.append(item)
            continue
        rule = quantity_rule(s, execution_date)
        desired = max(frozen, int(math.floor(projected_values[s] / reference + 1e-10))) if s in adjustable_names else frozen
        if s not in allowed:
            desired = min(desired, current)
        total_intent += desired * reference / nav
        delta = desired - current
        item.update(desired_quantity=desired, raw_difference=delta,
                    effective_target_weight=desired * reference / nav)
        if not delta:
            if item["exit_required"]:
                item["reason"] = "T_plus_1_or_registration_frozen"
            diagnostics.append(item)
            continue
        side = "buy" if delta > 0 else "sell"
        requested = abs(delta) if side == "buy" else min(abs(delta), available)
        q = round_order_quantity(requested, side, rule, current)
        rate = normal_limit_fraction(s, execution_date, st=bool(st.get(s, False)))
        limit = tick_price(reference * (1 + (rate if side == "buy" else -rate)))
        if q:
            order = Order(f"{run_id}:{account.date.date()}:{s}:{side}", s,
                          str(account.date.date()), str(day(execution_date).date()), side, q, limit,
                          0 if side == "sell" and s not in candidates else (1 if side == "sell" else 2))
            proposed.append(order)
        item.update(submitted_quantity=q, frozen_limit_price=limit,
                    reason="submitted" if q else "order_quantity_rule",
                    order_quantity_maximum_limited=requested > rule.maximum)
        diagnostics.append(item)
    # Impossible frozen floors may exceed one; prohibit additions in that case.
    free_cash = max(0., account.cash - account.tax_provision())
    if projection_infeasible:
        free_cash = 0.
    elif total_intent * nav > equity_budget + .005:
        raise AssertionError("Mechanical execution projection exceeded the available asset budget")
    if buy_notional_cap is not None:
        if not math.isfinite(buy_notional_cap) or buy_notional_cap < 0:
            raise ValueError("Invalid bridge-only buy budget")
        free_cash = min(free_cash, buy_notional_cap)
    quantities, _ = fair_buy_quantities(proposed, free_cash, execution_date)
    orders = [replace(o, quantity=quantities[o.order_id]) if o.side == "buy" else o for o in proposed
              if o.side == "sell" or quantities[o.order_id] > 0]
    sent = {o.security: o.quantity for o in orders}
    for row in diagnostics:
        old = row["submitted_quantity"]
        row["submitted_quantity"] = sent.get(row["security"], 0)
        if row["raw_difference"] > 0 and row["submitted_quantity"] < old:
            row["reason"] = "signal_cash_prefunding_reduced"
        row["free_cash_after_liability_reserve"] = free_cash
    if any(o.side == "buy" and o.security not in candidates for o in orders):
        raise AssertionError("Candidate-external purchase")
    return sorted(orders, key=lambda o: (o.priority, o.security)), diagnostics
