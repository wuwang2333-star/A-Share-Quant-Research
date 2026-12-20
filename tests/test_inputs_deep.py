"""前三类测试使用合成数据。最后一类只读脱敏批次日期表。"""
import csv
from collections import Counter
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from statistics import stdev
import unittest

from data_pipeline.deep.inputs import (
    Close, Observation, Statement, auxiliary_percentile, monthly_asof, one_day,
    robust_cross_section, statement_asof, trailing_volatility,
)


class ReturnTests(unittest.TestCase):
    def test_split_halt_and_resumption(self):
        rows = [Close(12), Close(6, 2), Close(6, traded=False), Close(9)]
        self.assertEqual(one_day(rows, 1), 0.)
        self.assertIsNone(one_day(rows, 2))
        self.assertAlmostEqual(one_day(rows, 3), .5)
        rows[2] = Close(float("nan"))
        self.assertIsNone(one_day(rows, 3))

    def test_prefix_equality_and_bad_link(self):
        rows = [Close(i + 10) for i in range(30)]
        self.assertIsNone(trailing_volatility(rows, 19))
        expected = stdev((i+1)/i-1 for i in range(10, 30))
        self.assertAlmostEqual(trailing_volatility(rows, 20), expected)
        rows[21] = Close(5555, 3)
        self.assertEqual(trailing_volatility(rows, 20), trailing_volatility(rows[:21], 20))
        for i in range(1, 5):
            rows[i] = replace(rows[i], broken_link=True)
        self.assertAlmostEqual(trailing_volatility(rows, 20), stdev((i+1)/i-1 for i in range(14, 30)))
        rows[5] = replace(rows[5], broken_link=True)
        self.assertIsNone(trailing_volatility(rows, 20))


class CrossSectionTests(unittest.TestCase):
    def test_sample_is_not_the_output_mask(self):
        rows = [Observation(x) for x in (1, 2, 3)]
        extras = [Observation(200, member=False), Observation(-200, suspended=True),
                  Observation(float("nan"))]
        out = robust_cross_section(rows + extras, minimum_pool=3)
        self.assertEqual(out[1], (0., True))
        self.assertAlmostEqual(out[2][0], 1 / 1.4826)
        self.assertEqual(out[3:], [(5., True), (-5., True), (0., False)])
        self.assertEqual(out[:3], robust_cross_section(rows, minimum_pool=3))

    def test_finite_but_flagged_counterexample(self):
        # 刻意制造与输入约定冲突的原始行，检验它对截面中位数的影响。
        rows = [Observation(x) for x in (1, 2, 3)]
        out = robust_cross_section(rows + [Observation(8, invalid=True)], minimum_pool=3)
        self.assertEqual(out[-1], (0., False))
        self.assertLess(out[1][0], 0.)

    def test_insufficient_and_degenerate_pool(self):
        for rows in ([Observation(i) for i in range(49)], [Observation(3)] * 50):
            self.assertTrue(all(not mask for _, mask in robust_cross_section(rows)))


class PublicationTests(unittest.TestCase):
    def test_version_selection_and_expiry(self):
        period = date(2040, 3, 31)
        first, later = date(2040, 4, 3), date(2040, 5, 9)
        rows = [Statement(period, later, 7, True), Statement(period, first, 4),
                Statement(period, first, 3, True), Statement(period, date(2040, 3, 1), 99)]
        self.assertIsNone(statement_asof(rows, period, first))
        self.assertEqual(statement_asof(rows, period, later), 4)
        self.assertEqual(statement_asof(rows, period, later + timedelta(days=1)), 7)
        self.assertEqual(statement_asof(rows, period, period + timedelta(days=550)), 7)
        self.assertIsNone(statement_asof(rows, period, period + timedelta(days=551)))
        with self.assertRaises(ValueError):
            statement_asof(rows + [rows[1]], period, later)

    def test_new_missing_month_is_not_backfilled(self):
        rows = [(date(2040, 5, 2), 1), (date(2040, 6, 1), None)]
        self.assertIsNone(monthly_asof(rows, date(2040, 4, 30)))
        self.assertEqual(monthly_asof(rows, date(2040, 5, 2)), 1)
        self.assertIsNone(monthly_asof(rows, date(2040, 6, 1)))

    def test_rank_ties_and_immature_labels(self):
        signal = date(2041, 1, 3)
        scores = [(date(2040, 2, i), date(2040, 2, i+2), p)
                  for i, p in enumerate([.3, .3, .9], start=1)]
        invalid = [(date(2040, 12, 31), date(2041, 1, 1), .99),
                   (date(2039, 11, 8), date(2039, 11, 9), .99)]
        self.assertEqual(auxiliary_percentile(scores + invalid, signal, .3), 2/3)
        with self.assertRaises(ValueError):
            auxiliary_percentile(invalid, signal, .3)


class ArchivedWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        table = Path(__file__).resolve().parents[1] / "data_pipeline/deep/windows.csv"
        with table.open(encoding="utf-8-sig", newline="") as f:
            cls.rows = list(csv.DictReader(f))

    def test_archive_chronology(self):
        self.assertEqual(Counter(r["module"] for r in self.rows),
                         dict(gru=2, tree=2, expert=2, transition=3, context=10, auxiliary=5))
        for r in self.rows:
            with self.subTest(module=r["module"], end=r["fit_last"]):
                for k, v in r.items():
                    if k != "module" and not k.endswith("_days") and v:
                        date.fromisoformat(v)
                self.assertLessEqual(r["fit_first"], r["fit_last"])
                self.assertLess(r["fit_last"], r["fit_label_end"])
                cutoff = r["fit_label_end"]
                if r["module"] in {"gru", "context", "auxiliary"}:
                    self.assertLess(cutoff, r["tune_first"])
                    self.assertLessEqual(r["tune_first"], r["tune_last"])
                    self.assertLess(r["tune_last"], r["tune_label_end"])
                    cutoff = r["tune_label_end"]
                if r["signal_first"]:
                    self.assertLess(cutoff, r["signal_first"][:4] + "-01-01")
                    self.assertLess(r["signal_first"], r["open_first"])
                    self.assertLess(r["signal_last"], r["open_last"])

    def test_independent_switches(self):
        def starts(module):
            return [r["signal_first"] for r in self.rows if r["module"] == module]
        self.assertEqual(starts("gru"), starts("tree"))
        self.assertEqual(starts("gru"), starts("expert"))
        self.assertEqual(starts("gru")[-1], "2021-12-31")
        self.assertLess(starts("context")[-1], starts("gru")[-1])
        self.assertGreater(starts("auxiliary")[0], starts("gru")[-1])


if __name__ == "__main__":
    unittest.main()
