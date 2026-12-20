"""Check rounded summaries only, never infer a daily path from yearly returns."""
import csv
from math import prod
from pathlib import Path
import unittest
from xml.etree import ElementTree

from evidence.chart import render

DATA = Path(__file__).resolve().parents[1] / "evidence"


def read(name):
    with (DATA / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class SummaryTests(unittest.TestCase):
    def test_full_period_and_benchmark(self):
        annual = read("annual.csv")
        totals = read("summary.csv")
        self.assertEqual([r["series"] for r in totals], ["strategy", "csi300_total_return"])
        for row, column in zip(totals, ("return_pct", "benchmark_pct"), strict=True):
            self.assertEqual((row["start_date"], row["end_date"]), ("2016-01-04", "2026-12-09"))
            n = int(row["days"])
            self.assertEqual(n, sum(int(r["days"]) for r in annual))
            compounded = prod(1 + float(r[column]) / 100 for r in annual)
            growth = 1 + float(row["return_pct"]) / 100
            # Rounded annual percentages compound with a small approximation error.
            self.assertAlmostEqual(compounded / growth, 1, delta=.0006)
            self.assertAlmostEqual(100 * (growth ** (252 / n) - 1), float(row["cagr_pct"]), delta=.006)
        self.assertGreaterEqual(float(totals[0]["drawdown_pct"]),
                                max(float(r["drawdown_pct"]) for r in annual))

    def test_cross_table_strategy_metrics(self):
        base = {r["year"]: r for r in read("deep/ablation.csv") if r["case"] == "base"}
        annual = read("annual.csv")
        for row in annual:
            self.assertEqual(row["year"], row["end_date"][:4])
            self.assertGreater(float(row["volatility_pct"]), 0)
            for key in ("days", "return_pct", "drawdown_pct", "sharpe", "exposure_pct", "turnover_pa"):
                self.assertEqual(row[key], base[row["year"]][key])
        for key in ("days", "return_pct", "cagr_pct", "drawdown_pct", "sharpe"):
            self.assertEqual(read("summary.csv")[0][key], base["all"][key])
        self.assertEqual(annual[-1]["end_date"], "2026-12-09")

    def test_chart_uses_annual_table(self):
        rows = read("annual.csv")
        actual = (DATA / "annual.svg").read_text(encoding="utf-8")
        self.assertEqual(actual, render(rows))
        svg = ElementTree.fromstring(actual)
        bars = svg.findall(".//{*}rect/{*}title")
        self.assertEqual(len(bars), 2 * len(rows))
        for i, row in enumerate(rows):
            for j, key in enumerate(("return_pct", "benchmark_pct")):
                self.assertTrue(bars[2 * i + j].text.endswith(row[key] + "%"))

    def test_continuous_returns(self):
        data = read("annual.csv")
        self.assertEqual([int(x["year"]) for x in data], list(range(2016, 2027)))
        self.assertEqual(sum(int(x["days"]) for x in data), 2656)
        for drop, expected in ((None, 26.03), ("2025", 20.37)):
            rows = [x for x in data if x["year"] != drop]
            days = sum(int(x["days"]) for x in rows)
            factor = prod(1 + float(x["return_pct"]) / 100 for x in rows)
            self.assertAlmostEqual((factor ** (252 / days) - 1) * 100, expected, delta=.015)

    def test_separate_origins(self):
        comparison = read("comparison.csv")
        self.assertEqual(len(comparison), 6)
        self.assertEqual({(r["initial"], r["version"]) for r in comparison},
                         {(i, v) for i in ("cash", "carry") for v in "ABC"})
        for row in comparison:
            self.assertEqual(int(row["days"]), 1195)
            factor = 1 + float(row["return_pct"]) / 100
            self.assertAlmostEqual((factor ** (252 / 1195) - 1) * 100,
                                   float(row["cagr_pct"]), delta=.01)
        a = next(x for x in comparison if x["version"] == "A" and x["initial"] == "carry")
        annual = [x for x in read("annual.csv") if x["year"] >= "2022"]
        factor = prod(1 + float(x["return_pct"]) / 100 for x in annual)
        self.assertAlmostEqual(float(a["return_pct"]), 100 * (factor - 1), delta=.08)

    def test_stress_baseline(self):
        stress = read("stress.csv")
        self.assertEqual(len(stress), 5)
        base, = [r for r in stress if float(r["slippage_multiple"]) ==
                 float(r["participation_multiple"]) == 1]
        self.assertEqual((base["cagr_pct"], base["drawdown_pct"]), ("26.03", "21.23"))
