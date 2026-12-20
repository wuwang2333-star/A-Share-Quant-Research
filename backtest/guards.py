"""补充分录和成交记录的输入校验，原版未在此处调用这些函数。"""
from decimal import Decimal
from math import isclose


def check_rows(book):
    """在复核入口阻断几类原离线摘录可接受的异常记录。"""
    days = {row['date'] for row in book['marks'][1:]}
    for table, key in [('orders', 'execution_date'), ('plan', 'execution'),
                       ('events', 'date'), ('positions', 'date')]:
        for row in book[table]:
            if row[key] not in days:
                raise ValueError(f'{table}: date outside calendar')
            for field in ('quantity', 'quantity_added', 'filled_quantity',
                          'sent_quantity', 'window_quantity', 'orders'):
                if field in row:
                    value = Decimal(str(row[field]))
                    if not value.is_finite() or value < 0 or value != value.to_integral_value():
                        raise ValueError(f'{table}: invalid {field}')
    sides = {}
    for order in book['orders']:
        if order['side'] not in ('buy', 'sell'):
            raise ValueError('invalid order side')
        sides[order['order_id']] = order['side']
    for event in book['events']:
        if event['kind'] in ('buy', 'sell') and sides.get(event['order_id']) != event['kind']:
            raise ValueError('posting direction disagrees with order')


def check_fill(order, quote, *, part, adv_limit, bp):
    """将 engine12.audit、audit12.check 的部分成交断言逐行改写。

    quote 来自独立的虚构行情，adv 为信号日可知的成交额均值。新增了
    成交窗口量与参考量一致性检查。参数由调用方提供。
    """
    q = order['filled_quantity']
    if q == 0:
        return
    if q < 0 or order['side'] not in ('buy', 'sell'):
        raise ValueError('invalid filled order')
    if not quote[order['side'] + 'able']:
        raise ValueError('trade blocked')
    if (order['window_status'] != 1 or order['window_quantity'] != quote['auction_qty']
            or q > quote['auction_qty'] * part // 100):
        raise ValueError('auction capacity')
    if float(order['notional']) > quote['adv'] * adv_limit + .005:
        raise ValueError('turnover capacity')
    raw = order['raw_daily_open']
    if abs(raw - quote['open']) > .00010001 or abs(raw - order['window_vwap']) >= 1.e-7:
        raise ValueError('opening quote mismatch')
    sign = 1 if order['side'] == 'buy' else -1
    move = sign * (float(order['fill_price']) - raw)
    if not -1.e-9 <= move <= raw * bp / 1.e4 + .010001:
        raise ValueError('price outside slippage band')
    if not isclose(move * q, order['slippage_yuan_vs_open'], rel_tol=0., abs_tol=.005):
        raise ValueError('slippage amount mismatch')
