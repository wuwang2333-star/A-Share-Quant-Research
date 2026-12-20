from dataclasses import replace
import unittest

from portfolio.constraints import Line, validate


class TargetTests(unittest.TestCase):
    def test_sold_capacity_cannot_be_reused(self):
        a = Line("X", "one", .22, 0., False)
        b = Line("Y", "one", .10, .25, True)
        with self.assertRaisesRegex(ValueError, "Sector"):
            validate([a, b], single=.28, sector=.38)
        ok = validate([a, replace(b, target=.15)], single=.28, sector=.38)
        self.assertAlmostEqual(ok["one"], .37)

    def test_hold_or_reduce_only(self):
        a = Line("X", "one", .4, .35, False)
        self.assertEqual(validate([a], single=.28, sector=.38), {"one": .4})
        with self.assertRaisesRegex(ValueError, "Single"):
            validate([replace(a, target=.41, can_add=True)], single=.28, sector=.38)
        with self.assertRaisesRegex(ValueError, "Ineligible"):
            validate([replace(a, held=.10, target=.20)], single=.28, sector=.38)

    def test_invalid_data_and_leverage(self):
        x = Line("X", "one", 0, .56, True)
        for cases in ([x, x], [replace(x, target=float("nan"))],
                      [replace(x, target=-.1)], [x, replace(x, name="Y", group="two")]):
            with self.assertRaises(ValueError):
                validate(cases, single=.65, sector=.70)
