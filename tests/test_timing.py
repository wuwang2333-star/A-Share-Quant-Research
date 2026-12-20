"""合成交易日历和行情。日期仅用于测试，不表示真实开市或实测区间。"""
from dataclasses import replace
from datetime import date, timedelta
from types import SimpleNamespace
import unittest

from data_pipeline.source_excerpt import one, row, timing_ok
from data_pipeline.timing import Quote, check_pair, gross_label, known_events, split


class TimingTests(unittest.TestCase):
    sessions = ("2040-12-31", "2041-01-03", "2041-01-04")

    def test_exactly_one_batch(self):
        self.assertEqual(one(["A"]), "A")
        for candidates in ([], ["A", "B"]):
            with self.assertRaises(ValueError):
                one(candidates)

    def test_year_boundary_is_anchored_to_signal(self):
        signal, execution, _ = self.sessions
        self.assertTrue(timing_ok(signal, execution, ["2039-12-31"]))
        self.assertFalse(timing_ok(signal, execution, ["2040-01-01"]))
        self.assertFalse(timing_ok(signal, execution, ["2039-12-31", execution]))
        with self.assertRaises(ValueError):
            timing_ok(signal, execution, ["2039-12-31", ""])

    def test_skipped_session_and_omitted_field(self):
        # 原函数只检查顺序与年份。即使漏报某一类截止日或跳过一日也可能返回真。
        day, nxt, later = self.sessions
        evidence = {"fit": "2038-06-01", "calibration": "2039-12-31"}
        required = ("fit", "calibration")
        self.assertTrue(timing_ok(day, later, [evidence["fit"]]))
        check_pair(self.sessions, day, nxt, evidence, required)
        for execution in (day, later):
            with self.assertRaisesRegex(ValueError, "next session"):
                check_pair(self.sessions, day, execution, evidence, required)
        with self.assertRaisesRegex(ValueError, "cutoff fields"):
            check_pair(self.sessions, day, nxt, {"fit": evidence["fit"]}, required)
        with self.assertRaises(ValueError):
            check_pair(self.sessions, day, nxt, dict(evidence, fit="2039-02-31"), required)

    def test_split_removes_overlap_even_when_exit_equals_calibration_start(self):
        days = [(date(2040, 1, 1) + timedelta(days=i)).isoformat() for i in range(18)]
        result = split(days, before=days[13], horizon=2, calibration_size=3)
        self.assertEqual(result.train, tuple(days[:4]))
        self.assertEqual(result.purged, tuple(days[4:7]))
        self.assertEqual(result.calibration, tuple(days[7:10]))
        self.assertEqual(result.immature, tuple(days[10:13]))
        self.assertEqual(result, split(days[:13], days[13], 2, 3))
        with self.assertRaises(ValueError):
            split(days, days[9], 2, 3)
        with self.assertRaises(ValueError):
            split(days + days[-1:], days[13], 2, 3)

    def test_observability_of_a_close(self):
        visible = row(0, (3, 9))
        self.assertEqual(visible[0, 1], 9)
        with self.assertRaises(KeyError):
            _ = visible[1]
        day, nxt, later = self.sessions
        allowed = dict(known_date=day, record_date=day)
        events = [allowed, dict(allowed, known_date=later), dict(allowed, record_date=later)]
        market = SimpleNamespace(ex={day: [allowed], nxt: events})
        self.assertEqual(known_events(market, day, nxt), [allowed])


class LabelTests(unittest.TestCase):
    # 信号 0，入场 1，离场 3。入场日除权不计，离场日除权计入。
    quotes = (Quote(7), Quote(10, 9), Quote(7, 2), Quote(4, 1.5), Quote(9))

    def test_label_maturity_and_post_exit_perturbation(self):
        self.assertIsNone(gross_label(self.quotes[:3], 0, 2))
        mature = gross_label(self.quotes[:4], 0, 2)
        self.assertAlmostEqual(mature, 0.2)
        self.assertEqual(gross_label(self.quotes[:4] + (Quote(999, bad_link=True),), 0, 2), mature)

    def test_endpoint_eligibility_and_link_quality(self):
        for pos in (1, 3):
            for invalid in (dict(opening=0), dict(opening=float("nan")), dict(live=False),
                            dict(suspended=True), dict(market_valid=False)):
                quotes = list(self.quotes)
                quotes[pos] = replace(quotes[pos], **invalid)
                self.assertIsNone(gross_label(quotes, 0, 2))
        for pos in (2, 3):
            quotes = list(self.quotes)
            quotes[pos] = replace(quotes[pos], bad_link=True)
            self.assertIsNone(gross_label(quotes, 0, 2))

    def test_future_halt_cannot_change_the_visible_input(self):
        changed = list(self.quotes)
        changed[3] = replace(changed[3], suspended=True)

        def eligibility(quotes, leak):
            today = row(0, quotes[0])[0]
            eligible = today.live and not today.suspended
            if leak:
                # 刻意制造错误。将事后的有效标签与收盘可评分条件相交。
                eligible = eligible and gross_label(quotes, 0, 2) is not None
            return eligible

        self.assertTrue(eligibility(self.quotes, leak=False))
        self.assertTrue(eligibility(changed, leak=False))
        self.assertTrue(eligibility(self.quotes, leak=True))
        self.assertFalse(eligibility(changed, leak=True))


if __name__ == "__main__":
    unittest.main()
