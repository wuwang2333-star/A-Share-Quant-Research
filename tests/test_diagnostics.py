"""Check cross-table identities after rounding. No historical microdata required."""
import csv
from math import prod
from pathlib import Path
import unittest

from evidence.deep.metrics import contribution, evaluate, midranks, paired_gaps, route_summary

HERE = Path(__file__).resolve().parents[1] / "evidence"


def read(name):
    with (HERE / (name + ".csv")).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def data(name):
    return read("deep/" + name)


class Examples(unittest.TestCase):
    def test_ties_label_hole_and_padding(self):
        self.assertEqual(midranks([3, 2, 2, 1]), [4, 2.5, 2.5, 1])
        ic, gap, count = evaluate([1, 2, 3, 0], [.04, None, .01, 9.99], 2)
        self.assertAlmostEqual(ic, 1.)
        self.assertAlmostEqual(gap, 150.)
        self.assertEqual(count, 1)
        with self.assertRaises(ValueError):
            evaluate([1, 1], [.02, .03], 1)

    def test_ic_can_disagree_with_top(self):
        ic, gap, _ = evaluate([1, 2, 3, 4, 5, 6], [.5, -.04, -.02, 0, .01, .02], 1)
        self.assertLess(ic, 0)
        self.assertGreater(gap, 0)

    def test_routing(self):
        n, move = route_summary([[.5, .5], [1., 0.]])
        self.assertEqual(n, [2., 1.])
        self.assertEqual(move, [.5])
        with self.assertRaises(ValueError):
            route_summary([[.6, .5]])

    def test_controlled_resampling(self):
        x = [.005, -.01, .002, .004, .001]
        y = [.003, .006, -.001, .002, -.002]
        kwargs = dict(width=3, repeats=15, seed=7)
        a, samples = paired_gaps(x, y, **kwargs)
        self.assertEqual(paired_gaps(x, x, **kwargs), (0., [0.] * 15))
        self.assertEqual(paired_gaps(y, x, **kwargs), (-a, [-z for z in samples]))
        full, windows = paired_gaps(x, y, width=len(x), repeats=12, seed=19)
        for s in windows:
            self.assertAlmostEqual(full, s)

    def test_record_and_payment(self):
        # Distribution recognized when receivable is booked. Never count payment twice.
        self.assertEqual(contribution(990, 1000, 0, 0, 0, 20), 10)
        self.assertEqual(contribution(700, 990, 0, 400, 1, 0), 109)
        self.assertEqual(contribution(1000, 0, 1000, 0, 3, 0), -3)


class ArchiveCrossChecks(unittest.TestCase):
    def test_sector_and_stock_reconcile(self):
        annual = {r["year"]: float(r["return_pct"]) for r in read("annual")}
        annual["all"] = 1045.76
        rows = data("contribution")
        self.assertEqual(len(rows), 24)
        for r in rows:
            self.assertEqual(float(r["net_pct"]), annual[r["year"]])
            self.assertAlmostEqual(float(r["gains_pp"]) + float(r["losses_pp"]),
                                   float(r["net_pct"]), delta=.016)
            for head, left in [("best_pp", "less_best_pp"), ("top10_pp", "less_top10_pp")]:
                self.assertAlmostEqual(float(r[head])+float(r[left]), float(r["net_pct"]), delta=.016)
            if r["year"] == "all":
                leaders = [s for s in data("leaders") if s["unit"] == r["unit"]]
                self.assertEqual(len(leaders), 10)
                self.assertAlmostEqual(sum(float(s["share_of_net_pct"]) for s in leaders),
                                       100 * float(r["top10_pp"]) / float(r["net_pct"]), delta=.51)

    def test_all_ablation_years(self):
        rows = data("ablation")
        self.assertEqual(len(rows), 84)
        for r in [z for z in rows if z["year"] == "all"]:
            parts = [z for z in rows if z["case"] == r["case"] and z["year"] != "all"]
            self.assertEqual(len({z["year"] for z in parts}), 11)
            self.assertEqual(sum(int(z["days"]) for z in parts), int(r["days"]))
            compound = prod(1+float(z["return_pct"])/100 for z in parts)
            cagr = 100*(compound**(252/int(r["days"]))-1)
            self.assertAlmostEqual(cagr, float(r["cagr_pct"]), delta=.015)

    def test_both_initial_conditions(self):
        rows = data("refit_years")
        self.assertEqual(len(rows), 30)
        for r in read("comparison"):
            x = [z for z in rows if z["version"] == r["version"] and z["initial"] == r["initial"]]
            self.assertEqual(len({z["year"] for z in x}), 5)
            self.assertEqual(sum(int(z["days"]) for z in x), int(r["days"]))
            result = prod(1+float(z["return_pct"])/100 for z in x)
            self.assertAlmostEqual((result-1)*100, float(r["return_pct"]), delta=.09)
        for mode in ["cash", "carry"]:
            b, c = sorted((r for r in rows if r["initial"] == mode and r["year"] == "2022"
                           and r["version"] != "A"), key=lambda z:z["version"])
            self.assertEqual({**b, "version":"C"}, c)

    def test_sample_counts_and_dispersion(self):
        for table, field in [("ranking", "horizon"), ("initializations", "branch")]:
            rows = data(table)
            self.assertEqual(len(rows), 36)
            for x in (r for r in rows if r["period"] == "all"):
                items = [z for z in rows if z[field] == x[field] and z["version"] == x["version"]
                         and z["period"] != "all"]
                n = int(x["observations"])
                self.assertEqual(n, sum(int(z["observations"]) for z in items))
                if field == "horizon":
                    for metric, eps in [("rank_ic", .00011), ("top10_minus_pool_bp", .011)]:
                        weighted = sum(int(z["observations"]) * float(z[metric]) for z in items) / n
                        self.assertAlmostEqual(weighted, float(x[metric]), delta=eps)
                else:
                    for z in items + [x]:
                        for k in ["ic", "gap_bp"]:
                            lo, mid, hi = [float(z[k + suffix]) for suffix in ("_p10", "_p50", "_p90")]
                            self.assertTrue(lo <= mid <= hi)

    def test_pair_delta_sign_and_interval(self):
        overall = {r["version"]: float(r["cagr_pct"]) for r in read("comparison")
                   if r["initial"] == "cash"}
        self.assertEqual(len(data("paired")), 12)
        for r in data("paired"):
            if r["start"] == "2022":
                a, b = r["comparison"].split("-")
                self.assertAlmostEqual(float(r["actual_pp"]), overall[a] - overall[b], delta=.016)
            self.assertLessEqual(float(r["p025_pp"]), float(r["p50_pp"]))
            self.assertLessEqual(float(r["p50_pp"]), float(r["p975_pp"]))

    def test_risk_log_and_target_are_separate(self):
        total, early, later = data("execution_checks")
        for k in ["days", "logged_over_cap", "target_over_cap", "two_sided_days",
                  "buy_filled_sell_short_days"]:
            self.assertEqual(int(total[k]), int(early[k]) + int(later[k]))
        self.assertEqual((int(total["logged_over_cap"]), int(total["target_over_cap"])), (0, 11))
        self.assertGreater(float(total["max_above_cap_pp"]), 0.)
        self.assertLessEqual(float(total["max_above_cap_pp"]), float(total["max_target_minus_log_pp"]))

    def test_experiment_coverage(self):
        self.assertEqual(len(data("exposure")), 12)
        self.assertEqual(len(data("scale")), 4)
        self.assertEqual(len(data("selection")), 4)
        self.assertEqual(len(data("routing")), 4)
        for r in data("routing"):
            self.assertTrue(1 <= float(r["effective_p10"]) <= float(r["effective_median"]) <= 5)
        self.assertEqual(len(data("calibration")), 6)
        for r in data("calibration"):
            self.assertTrue(0 <= float(r["all_at_floor_pct"]) <= float(r["any_at_floor_pct"]) <= 100)
