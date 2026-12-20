"""No tensor library required. Optional model checks are described in models/deep."""

import unittest
from math import inf
from random import Random

from models.deep.calibration import Observation, binary_probabilities, fit_slope
from models.deep.tree import queries


def slope(rows, peers=False):
    return fit_slope(rows, first_day=3, first_use=8, peer_relative=peers,
                     prior=0.0, penalty=1.0)


class CalibrationTests(unittest.TestCase):
    def test_dates_have_equal_weight_despite_unequal_cross_sections(self):
        rows = [Observation(3, 4, 0, x, 2 * x) for x in (-1, 1)]
        rows.extend(Observation(4, 5, 0, x, 4 * x) for x in (-1, 1, -1, 1))
        # Per-day covariances 2 and 4, both day variances 1.
        self.assertAlmostEqual(slope(rows), 1.5)

    def test_peer_centering_removes_between_group_effects(self):
        rows = [Observation(4, 5, k, x + k * 20, x - k * 20)
                for k in (0, 1) for x in (-1, 1)]
        self.assertAlmostEqual(slope(rows, peers=True), 0.5)
        self.assertLess(slope(rows), 0)

    def test_boundary_or_invalid_row_cannot_enter_calibration(self):
        for row in [Observation(2, 4, 0, 1, 1), Observation(4, 8, 0, 1, 1),
                    Observation(4, 4, 0, 1, 1), Observation(4, 5, 0, inf, 1)]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                slope([row])

    def test_extreme_logits_preserve_probability_budget(self):
        fits = [(0, 1, 0, 1)] * 2
        self.assertEqual(binary_probabilities([1e6, -1e6], fits, cap=1), (1, 0))
        self.assertEqual(binary_probabilities([1e6, 1e6], fits, cap=0.8), (0.4, 0.4))
        with self.assertRaises(ValueError):
            binary_probabilities([1, 2], [(0, 0, 0, 1)] * 2, cap=1)


class QueryTests(unittest.TestCase):
    def test_rows_labels_and_dates_stay_aligned_after_randomization(self):
        days = [[([2], 1, 0), None, ([0], 0, 1)], [([1], 0, 0), ([2], 1, 0)]]
        for seed in range(5):
            x, y, groups = queries(days, rng=Random(seed))
            self.assertEqual(groups, [2, 2])
            self.assertEqual(y, [row[0] for row in x])
            self.assertCountEqual(y[:2], [0, 2])
            self.assertCountEqual(y[2:], [1, 2])

    def test_conflicting_labels_empty_days_and_ragged_inputs(self):
        for day in [[([0], 1, 1)], [None], [([1], 0, 0), ([2, 3], 1, 0)]]:
            with self.subTest(day=day), self.assertRaises(ValueError):
                queries([day], rng=Random(0))
