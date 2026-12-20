import unittest
from math import inf, nan
from random import Random

from models.ranking import grouped_rows, ordinal, scaled_window, split_dates


class ModelInputTests(unittest.TestCase):
    def test_label_on_boundary_is_excluded_from_previous_fold(self):
        rows = [(0, 2), (1, 3), (2, 4), (3, 5), (4, 6), (5, 7), (6, 8)]
        self.assertEqual(split_dates(rows, 3, 6), ([0], [3]))

    def test_bad_training_calendar(self):
        for rows in ([(0, 1), (0, 2)], [(0, 1), (3, 3)], [(1, 4), (3, 6)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                split_dates(rows, 3, 6)

    def test_ranking_queries_are_contiguous_and_reproducible(self):
        masks = [[True, False, True], [True, True, True], [False, True]]
        sizes, rows = grouped_rows(masks, Random(123))
        self.assertEqual((sizes, rows), grouped_rows(masks, Random(123)))
        self.assertEqual(sizes, [2, 3, 1])
        self.assertEqual([day for day, _ in rows], [0, 0, 1, 1, 1, 2])
        self.assertCountEqual(rows, [(0, 0), (0, 2), (1, 0), (1, 1), (1, 2), (2, 1)])
        with self.assertRaises(ValueError):
            grouped_rows([[False]], Random(123))

    def test_scale_never_uses_the_gap_or_future(self):
        # Fit on [1, 2, 3, 4, 5], then skip one session before the window.
        fit = range(5)
        for gap, future in [(0, 0), (-1e8, 1e8), (nan, nan)]:
            series = [1, 2, 3, 4, 5, gap, 7, 9, future]
            self.assertEqual(scaled_window(series, fit, 7, 2), (2.0, 3.0))

    def test_scale_rejects_incomplete_windows_and_future_fitting(self):
        series = [1, 2, 3, 4, nan]
        for fit, end, length in [([0, 1], 3, 5), ([0, 4], 3, 1), ([0, 1], 4, 1)]:
            with self.subTest(fit=fit, end=end, length=length), self.assertRaises(ValueError):
                scaled_window(series, fit, end, length)
        with self.assertRaises(ValueError):
            scaled_window([1, 1, 2], [0, 1], 2, 1)

    def test_padding_and_ties_are_invariant_to_slot_order(self):
        ids = [9, -1, 8, 3, -1]
        scores = [-2.0, nan, 4.0, 4.0, inf]
        self.assertEqual(ordinal(scores, ids), [3, 0, 2, 1, 0])
        self.assertEqual(ordinal(scores[::-1], ids[::-1]), [0, 1, 2, 0, 3])

    def test_bad_score_alignment(self):
        for scores, ids in [([nan], [7]), ([inf], [7]), ([1, 2], [7, 7]), ([1], [])]:
            with self.subTest(scores=scores, ids=ids), self.assertRaises(ValueError):
                ordinal(scores, ids)
