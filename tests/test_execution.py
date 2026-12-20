"""Synthetic examples for the selected stage-12 execution dependencies."""
from dataclasses import replace
from fractions import Fraction
from math import nan
from types import SimpleNamespace
import unittest

from execution.auction import fill_auction
from execution.example import BUY, OLD, NEXT, LATER, ExampleAccount, demo, plan
from execution.matching import OpeningBar, Scenario, prefund_orders
from execution.orders import expected_inventory, fair_buy_quantities, orders_from_targets
from execution.rules import (EvidenceRequired, QuantityRule, day, money, round_order_quantity,
                             valid_order_quantity)


class ExecutionTests(unittest.TestCase):
    def test_cash_and_odd_partial_fill(self):
        acc, diagnostics, orders = demo()
        buy, sell = orders[BUY], orders[OLD]
        self.assertEqual((buy["quantity"], buy["sent_quantity"], buy["filled_quantity"],
                          buy["cancelled_quantity"]), (200, 200, 150, 50))
        self.assertEqual((sell["quantity"], sell["filled_quantity"]), (200, 200))
        self.assertEqual((buy["fill_price"], sell["fill_price"]), (10.01, 9.99))
        self.assertEqual((acc.quantity(OLD), acc.sellable(OLD)), (100, 0))
        self.assertEqual((acc.quantity(BUY), acc.sellable(BUY)), (150, 0))
        self.assertEqual(acc.cash, money(2400 + 1998 - 1501.50 - buy["cash_fee"] - sell["cash_fee"]))
        self.assertEqual(next(d for d in diagnostics if d["security"] == BUY)["reason"],
                         "signal_cash_prefunding_reduced")

    def test_no_same_auction_sale_credit(self):
        acc = ExampleAccount(cash=101.)
        orders, _ = plan(acc)
        self.assertEqual([(o.side, o.quantity) for o in orders], [("sell", 200)])
        orders, _ = plan(ExampleAccount())
        acc.open_session()
        sent, _ = prefund_orders(acc, orders)
        self.assertEqual([o.security for o in sent], [OLD])

    def test_limit_reserves_even_when_unfilled(self):
        normal = demo()[2][BUY]
        for kwargs in (dict(status=0), dict(status=2, shares=0), dict(shares=1),
                       dict(opening=11.), dict(suspended=True), dict(adv=0.)):
            with self.subTest(kwargs=kwargs):
                blocked = demo(**kwargs)[2][BUY]
                self.assertEqual(blocked["filled_quantity"], 0)
                for k in ("quantity", "reservation", "sent_quantity", "limit_price"):
                    self.assertEqual(blocked[k], normal[k])
        self.assertEqual(demo(opening=11.)[2][BUY]["reason"], "limit_queue_not_observable")

    def test_dual_caps_and_integer_rounding(self):
        for shares in [13, 99, 1874, 1875, 2300, 5000]:
            for adv in [1000., 12500., 1000000.]:
                buy = demo(shares=shares, adv=adv)[2][BUY]
                limit = min(200, shares * 8 // 100, int(adv * 2 / 100 / 10.01))
                self.assertEqual(buy["filled_quantity"], limit)

    def test_double_submission_and_skipped_date(self):
        acc = ExampleAccount()
        orders, _ = plan(acc)
        with self.assertRaises(ValueError):
            orders_from_targets(acc, {}, acc.price, LATER, candidates=[])
        acc.open_session()
        with self.assertRaises(ValueError):
            prefund_orders(acc, [orders[0], orders[0]])
        with self.assertRaises(ValueError):
            prefund_orders(acc, [replace(orders[0], execution_date=LATER)])

    def test_cash_scaling_order_and_residuals(self):
        orders, _ = plan(ExampleAccount())
        buy = next(o for o in orders if o.side == "buy")
        both = [buy, replace(buy, order_id="other", security="MAIN_CORAL")]
        for cash in [0., 1099., 1120., 2210., 3330., 9999.]:
            result, spent = fair_buy_quantities(both, cash, NEXT)
            self.assertEqual((result, spent), fair_buy_quantities(both[::-1], cash, NEXT))
            self.assertLessEqual(spent, cash)
            self.assertTrue(all(q in (0, 100, 200) for q in result.values()))

    def test_inconsistent_corporate_action_and_delayed_shares(self):
        acc = ExampleAccount()
        acc.share_claims = [SimpleNamespace(credited=False, security=OLD, ex_date=day(NEXT),
                                            record_quantity=301, ratio=Fraction(11, 10),
                                            available_date=day(LATER))]
        held, free = expected_inventory(acc, NEXT)
        self.assertEqual((held[OLD], free[OLD]), (330, 200))
        with self.assertRaises(EvidenceRequired):
            orders_from_targets(acc, {}, acc.price, NEXT, candidates=[], known_ex_holdings={OLD: 300})

    def test_invalid_or_external_targets(self):
        acc = ExampleAccount()
        for targets in ({BUY: nan}, {BUY: -0.1}, {"MAIN_OTHER": .1}, {BUY: .7, OLD: .5}):
            with self.assertRaises(ValueError):
                orders_from_targets(acc, targets, acc.price, NEXT, candidates=[BUY])
        submitted, _ = orders_from_targets(acc, {BUY: .2}, acc.price, NEXT,
                                           candidates=[BUY], buy_allowed=set())
        self.assertFalse(any(o.side == "buy" for o in submitted))

    def test_trade_without_reference_or_verified_price(self):
        acc = ExampleAccount()
        orders, _ = plan(acc)
        acc.open_session()
        bars = {o.security: OpeningBar(10., 11., 9., 1e6, daily_volume=5000) for o in orders}
        with self.assertRaises(AssertionError):
            fill_auction(acc, orders, bars, Scenario(), {o.security: (1, 1500, 9.5)
                                                       for o in orders}, participation=.08)

    def test_current_rounding_contract(self):
        # Characterization, not a recommendation. A valid mixed residual may
        # shrink to a smaller round lot when this is not a full exit.
        r = QuantityRule(100, 100, 1_000_000)
        self.assertTrue(valid_order_quantity(150, "sell", r, 250))
        self.assertEqual(round_order_quantity(150, "sell", r, 250), 100)
        self.assertEqual(round_order_quantity(250, "sell", r, 250), 250)
