"""Gaps between risk measurement, proposed quantities and realized inventory.

Synthetic exposure examples test the contract. They are not historical findings.
"""
from dataclasses import replace
from math import nan, sqrt
import unittest

from execution.example import BUY, OLD, NEXT, ExampleAccount, plan
from portfolio.deep.lots import quantities
from portfolio.deep.risk import close_state, compare, risk
from portfolio.deep.transition import demo, trim


class RiskTests(unittest.TestCase):
    def test_path_dependence_and_liability_reserve(self):
        whole, recent, available = close_state([155, 94, 110, 99],
                                               cash=32, provision=10, recent=3)
        self.assertAlmostEqual(whole, 1 - 99 / 155)
        self.assertAlmostEqual(recent, .1)
        self.assertAlmostEqual(available, 22 / 99)
        self.assertEqual(close_state([99], cash=8, provision=12, recent=3), (0, 0, 0))

    def test_missing_return_uses_all_columns_including_zero_weight(self):
        h = [(nan, .04, .08), (nan, nan, nan), (.01, .04, .08)]
        value = risk(h, [.5, 0, 0], short=2, floor=0.)
        self.assertEqual(value.blank_rows, 1)
        self.assertEqual(value.projected, (.03, 0., .005))
        lower = risk([r[:2] for r in h], [.5, 0], short=2, floor=0.)
        self.assertAlmostEqual(lower.projected[0], .02)
        self.assertGreater(value.annual, lower.annual)

    def test_short_sample_risk_and_floor(self):
        h = [[0.], [0.], [.01], [-.01]]
        self.assertAlmostEqual(risk(h, [.5], short=2, floor=0.).annual, .005 * sqrt(504))
        self.assertAlmostEqual(risk([[nan]] * 3, [.5], short=2, floor=.03).annual, .015)
        with self.assertRaises(ValueError):
            risk(h, [.2, .3], short=2, floor=0.)

    def test_uniform_shrink_is_exact_when_weights_only_scale(self):
        h = [[.025], [-.025]] * 4
        unit = risk(h, [.54], short=4, floor=.04)
        x = compare(h, full=[.54], target=[.18], held=[.45],
                    limit=unit.annual / 3, short=4, floor=.04)
        self.assertAlmostEqual(x.scale, 1 / 3)
        self.assertAlmostEqual(x.forecast, x.submitted_target.annual)
        self.assertGreater(x.held.annual, x.forecast)

    def test_smaller_queued_basket_can_have_larger_risk(self):
        # Removing one leg from a negatively correlated pair can undo hedging.
        h = [[.06, -.06], [-.06, .06]] * 4
        x = compare(h, full=[.13, .13], target=[.13, 0.], held=[0., 0.],
                    limit=.09, short=4, floor=.035)
        self.assertAlmostEqual(x.forecast, .0091)
        self.assertLess(x.forecast, .09)
        self.assertGreater(x.submitted_target.annual, .09)


class TradingTests(unittest.TestCase):
    def test_identical_plan_but_one_leg_cannot_fill(self):
        matched = demo()
        stalled = demo(sale_halted=True)
        for key in ('requests', 'sent', 'used', 'planned'):
            self.assertEqual(matched[key], stalled[key])
        self.assertEqual([o.quantity for o in matched['requests']], [200, 200])
        self.assertEqual([o.quantity for o in matched['sent']], [100, 100])
        self.assertEqual(matched['used'], {'sell': 1000., 'buy': 1000.})
        self.assertEqual(matched['fills'], {'sell': 100, 'buy': 100})
        self.assertEqual(stalled['fills'], {'sell': 0, 'buy': 100})
        self.assertAlmostEqual(matched['planned'], 3000 / 5300)
        self.assertAlmostEqual(matched['after'], 3000 / (3000 + 2387.48 - 100))
        self.assertAlmostEqual(stalled['after'], 4000 / (4000 + 1393.99 - 100))
        self.assertGreater(stalled['cash'], 100.)

    def test_original_lot_budget_boundaries(self):
        account = ExampleAccount()
        orders, _ = plan(account)
        for order in orders:
            for room, shares in [(0, 0), (999.99, 0), (1000, 100), (1999.99, 100), (2000, 200)]:
                with self.subTest(side=order.side, room=room):
                    actual = quantities([order], order.side, room, account.price,
                                        {OLD: 300, BUY: 0}, NEXT, 5300., {}, {'sides': 0})
                    self.assertEqual(sum(o.quantity for o in actual), shares)
                    self.assertLessEqual(shares * 10., room)

    def test_same_total_can_mask_a_different_basket(self):
        # Artificial order, supplied both ways. No production priority is inferred.
        orders, _ = plan(ExampleAccount())
        a = next(o for o in orders if o.side == 'buy')
        b = replace(a, security='MAIN_TAN', order_id='B')
        for sequence in ([a, b], [b, a]):
            output = quantities(sequence, 'buy', 3000, {a.security: 10, b.security: 10},
                                {a.security: 0, b.security: 0}, NEXT, 9000., {},
                                {'sides': 2, 'prorate': 1.})
            self.assertEqual([(o.security, o.quantity) for o in output],
                             [(sequence[0].security, 200), (sequence[1].security, 100)])

    def test_budget_or_calendar_violation(self):
        account = ExampleAccount()
        orders, diagnostics = plan(account)
        base = dict(caps=dict(sell=1000., buy=1000.), gross=2000., cash=1000.,
                    quotes=account.price, nav=5300., day=NEXT)
        for update in (dict(gross=1999.), dict(cash=999.), dict(day='2099-01-01')):
            with self.subTest(update=update), self.assertRaises(ValueError):
                trim(orders, diagnostics, **dict(base, **update))
