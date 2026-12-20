"""合成交易账本。金额和股数由手工计算，独立于待测核对代码。"""


def sample_fee(value, side, day):
    """虚构收费方式，用于检验费用符号和分位换算。输入和输出均为分。"""
    return 33 + ((value + 250) // 500 if side == 'sell' else 0)


def toy_book():
    """虚构的四个连续交易日，周五收盘计划在下周一执行。"""
    d0, d1, d2, d3 = '2099-01-08', '2099-01-09', '2099-01-12', '2099-01-13'
    stock = 'DEMO_A'
    orders = [
        dict(order_id='A', security=stock, side='buy', signal_date=d0, execution_date=d1,
             quantity=100, sent_quantity=100, filled_quantity=100, window_quantity=1253,
             window_status=1, fill_price='10.00', notional='1000', cash_fee='0.33'),
        dict(order_id='B', security=stock, side='sell', signal_date=d1, execution_date=d2,
             quantity=100, sent_quantity=100, filled_quantity=0, window_quantity=0,
             window_status=0, notional='0', cash_fee='0'),
        dict(order_id='C', security=stock, side='sell', signal_date=d2, execution_date=d3,
             quantity=110, sent_quantity=100, filled_quantity=40, window_quantity=501,
             window_status=1, fill_price='10.00', notional='400', cash_fee='1.13'),
    ]
    events = [
        dict(date=d1, security=stock, kind='buy', quantity=100, order_id='A',
             cash_change='-1000.33'),
        dict(date=d1, security=stock, kind='record_share_entitlement', cash_change='0'),
        dict(date=d1, security=stock, kind='record_dividend_entitlement', cash_change='0'),
        dict(date=d2, security=stock, kind='share_distribution', quantity_added=10,
             cash_change='0'),
        dict(date=d2, security=stock, kind='recognize_dividend_receivable',
             claim_id='D', gross_receivable='20', cash_change='0'),
        dict(date=d3, security=stock, kind='pay_dividend', claim_id='D', cash_change='20'),
        dict(date=d3, security=stock, kind='sell', quantity=40, order_id='C',
             cash_change='398.87'),
    ]
    positions = [
        dict(date=d1, security=stock, price='10', quantity=100),
        dict(date=d2, security=stock, price='9', quantity=110),
        dict(date=d3, security=stock, price='10', quantity=70),
    ]
    marks = [
        dict(date=d0, cash='2000', NAV='2000', equity_risk_exposure=0),
        dict(date=d1, cash='999.67', NAV='1999.67', market_value='1000', holdings=1,
             dividend_receivable='0', transaction_fees='0.33', equity_risk_exposure=1000/1999.67),
        dict(date=d2, cash='999.67', NAV='2009.67', market_value='990', holdings=1,
             dividend_receivable='20', transaction_fees='0', equity_risk_exposure=990/2009.67),
        dict(date=d3, cash='1418.54', NAV='2118.54', market_value='700', holdings=1,
             dividend_receivable='0', transaction_fees='1.13', equity_risk_exposure=700/2118.54),
    ]
    plan = [
        dict(date=d0, execution=d1, actual=0, gross=0.5, pace=1, buy=1000, signal_cash=2000, orders=1),
        dict(date=d1, execution=d2, actual=1000/1999.67, gross=1000/1999.67, pace=1,
             buy=0, signal_cash='999.67', orders=1),
        dict(date=d2, execution=d3, actual=990/2009.67, gross=990/2009.67, pace=1,
             buy=0, signal_cash='999.67', orders=1),
    ]
    tab = [
        {'日期': d1, '收盘净值': 0.999835},
        {'日期': d2, '收盘净值': 1.004835},
        {'日期': d3, '收盘净值': 1.05927},
    ]
    return dict(orders=orders, positions=positions, events=events, plan=plan, marks=marks,
                tab=tab, initial_cash=2000, fee=sample_fee, part=8)
