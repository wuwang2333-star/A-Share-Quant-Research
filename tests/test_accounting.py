"""全部为新建的行为测试。部分用例刻意记录原离线摘录的检查盲区。"""
import unittest
from math import sqrt
from statistics import StatisticsError

from backtest.example import toy_book
from backtest.guards import check_fill, check_rows
from backtest.ledger import cents, ledgers, stat


class LedgerTests(unittest.TestCase):
    def test_flat_key_collision_on_unknown_instrument(self):
        # Scalar illustration of audit10.check_inventory, no external data.
        def encode(day_index, security_index, width):
            return day_index * width + security_index
        self.assertEqual(encode(1, -1, 4), encode(0, 3, 4))
        self.assertGreaterEqual(encode(1, -1, 4), 0)

    def test_partial_fill_dividend_and_shares(self):
        book = toy_book()
        check_rows(book)
        self.assertEqual(ledgers(**book), (3, 2, 4))

    def test_single_field_corruption(self):
        # 每次只改一格，确保必须从多个表独立相互核对。
        changes = [
            ('plan', 0, 'date', '2099-01-09'),
            ('plan', 1, 'actual', 0),
            ('plan', 2, 'gross', 1.1),
            ('plan', 0, 'signal_cash', 999),
            ('orders', 1, 'signal_date', '2099-01-12'),
            ('orders', 2, 'order_id', 'A'),
            ('orders', 2, 'sent_quantity', 39),
            ('orders', 2, 'window_quantity', 499),  # 8% 向下取整只能成交 39 股
            ('orders', 0, 'window_status', 0),
            ('orders', 0, 'fill_price', '10.01'),
            ('orders', 0, 'cash_fee', '0.32'),
            ('marks', 1, 'transaction_fees', '0.34'),
            ('events', 0, 'cash_change', '-1000'),
            ('events', 3, 'quantity_added', 11),
            ('events', 4, 'gross_receivable', '21'),
            ('events', 5, 'cash_change', '19.99'),
            ('marks', 2, 'cash', '1019.67'),
            ('marks', 2, 'dividend_receivable', 0),
            ('positions', 2, 'quantity', 71),
            ('positions', 2, 'price', '9.99'),
            ('marks', 3, 'NAV', '2118.55'),
            ('tab', 2, '收盘净值', 1.05),
        ]
        for table, row, field, new_value in changes:
            with self.subTest(table=table, row=row, field=field):
                book = toy_book()
                book[table][row][field] = new_value
                with self.assertRaises(AssertionError):
                    ledgers(**book)

    def test_missing_trade_posting(self):
        book = toy_book()
        book['events'].pop()
        with self.assertRaises(AssertionError):
            ledgers(**book)

    def test_missing_calendar_row(self):
        book = toy_book()
        book['tab'].pop()
        with self.assertRaises(ValueError):
            ledgers(**book)

    def test_known_ledger_gaps(self):
        # 原离线摘录能通过的三种坏输入。附加检查应把它们逐一拦下。
        for case in ('direction', 'fraction', 'orphan'):
            with self.subTest(case=case):
                book = toy_book()
                if case == 'direction':
                    book['events'][0]['kind'] = 'sell'
                elif case == 'fraction':
                    book['positions'][0]['quantity'] = '100.25'
                else:
                    book['events'].append(dict(book['events'][0], date='2099-02-01'))
                self.assertEqual(ledgers(**book), (3, 2, 4))
                with self.assertRaises(ValueError):
                    check_rows(book)


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.order = dict(toy_book()['orders'][0], raw_daily_open=9.99,
                          window_vwap=9.99, slippage_yuan_vs_open=1.0)
        self.quote = dict(open=9.99, buyable=True, sellable=True, auction_qty=1253, adv=50000)
        self.limits = dict(part=8, adv_limit=.02, bp=16)

    def test_buy_and_sell_slippage(self):
        check_fill(self.order, self.quote, **self.limits)
        sell = dict(toy_book()['orders'][2], raw_daily_open=10.01,
                    window_vwap=10.01, slippage_yuan_vs_open=.40)
        quote = dict(self.quote, open=10.01, auction_qty=501)
        check_fill(sell, quote, **self.limits)
        with self.assertRaisesRegex(ValueError, 'slippage band'):
            check_fill(dict(sell, fill_price='10.02'), quote, **self.limits)

    def test_reference_limits_and_execution(self):
        changes = [
            ({}, {'open': 9.98}, 'quote'),
            ({}, {'buyable': False}, 'blocked'),
            ({}, {'auction_qty': 1550}, 'auction capacity'),
            ({}, {'adv': 49999}, 'turnover capacity'),
            ({'fill_price': '10.04'}, {}, 'slippage band'),
            ({'slippage_yuan_vs_open': 0}, {}, 'slippage amount'),
        ]
        for order, quote, reason in changes:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                check_fill(dict(self.order, **order), dict(self.quote, **quote), **self.limits)


class PerformanceTests(unittest.TestCase):
    def test_cash_rounding(self):
        self.assertEqual(cents('0.005'), 1)
        self.assertEqual(cents('-0.005'), -1)

    def test_metrics_include_initial_value_and_sample_std(self):
        # 两期先跌 20% 后涨 25%，回到原点。样本标准差为 0.45 / sqrt(2)。
        result = stat([1.0, .8, 1.0])
        self.assertAlmostEqual(result['净收益%'], 0.)
        self.assertAlmostEqual(result['最大回撤%'], 20.)
        self.assertAlmostEqual(result['年化波动率%'], 45 * sqrt(126))
        self.assertAlmostEqual(result['夏普'], .025 * sqrt(504) / .45)
        path = [1.0] * 252 + [1.1]
        self.assertAlmostEqual(stat(path)['年化净收益%'], 10.)

    def test_original_offline_stat_edge_cases(self):
        with self.assertRaises(ZeroDivisionError):
            stat([1.0, 1.0, 1.0])
        with self.assertRaises(StatisticsError):
            stat([1.0, 1.1])
