"""合成对照。外给计划额度，观察手数缩减和买卖两侧实际成交不对称。"""
from math import isfinite

from execution.auction import fill_auction
from execution.example import BUY, OLD, NEXT, ExampleAccount
from execution.matching import OpeningBar, Scenario
from execution.orders import orders_from_targets
from portfolio.constraints import Line, validate

from .lots import quantities


def trim(orders, rows, *, caps, gross, cash, quotes, nav, day):
    """改写 engine12.orders_at_close 的外层。保留整手分配器，预算和顺序由调用者给出。

    输入限于同一信号日、按参考价且已经预留现金的模拟订单。预算、报价与股数以外的
    金额均为元。调用后仍需检查限价预留、费用、股份可卖性和实际成交回报。
    """
    if set(caps) != {'sell', 'buy'} or not all(isfinite(x) and x >= 0
                                               for x in (*caps.values(), gross, cash)):
        raise ValueError("invalid budgets")
    if not isfinite(nav) or nav <= 0 or len({o.security for o in orders}) != len(orders):
        raise ValueError("invalid NAV or duplicate order")
    if any(o.side not in caps or o.execution_date != day or not o.signal_date < day or
           not isfinite(quotes[o.security]) or quotes[o.security] <= 0 for o in orders):
        raise ValueError("invalid order or reference")
    held = {r['security']: r['projected_quantity'] for r in rows}
    sent = []
    used = {}
    for side in ('sell', 'buy'):
        side_orders = [o for o in orders if o.side == side]
        requested = sum(o.quantity * quotes[o.security] for o in side_orders)
        # 样例仅启用通用整手分配。不传真实流动性估计、额度算法或策略队列。
        result = quantities(side_orders, side, min(requested, caps[side]),
                            quotes, held, day, nav, {}, {'sides': 0})
        used[side] = sum(o.quantity * quotes[o.security] for o in result)
        sent.extend(result)
    if used['buy'] > cash + .005 or sum(used.values()) > gross + .005:
        raise ValueError("purchase cash or gross budget exceeded")
    return sent, used


def demo(*, sale_halted=False):
    """两笔申请各 200 股，按外给金额截成各 100 股，再对照卖单是否能成交。"""
    account = ExampleAccount()
    nav = account.nav()['NAV']
    target = {OLD: 1000 / nav, BUY: 2000 / nav}
    validate([Line(OLD, 'alpha', 3000 / nav, target[OLD], False),
              Line(BUY, 'beta', 0., target[BUY], True)], single=.6, sector=.7)
    requests, diagnostics = orders_from_targets(account, target, account.price,
                                                 NEXT, candidates=[BUY])
    sent, used = trim(requests, diagnostics, caps={'sell': 1480., 'buy': 1580.},
                      gross=3060., cash=account.cash - account.tax_provision(),
                      quotes=account.price, nav=nav, day=NEXT)
    planned = (3000 + used['buy'] - used['sell']) / nav
    # 从这里起才有开盘信息。此前两种情形的请求、额度、股数和参考价应完全相同。
    account.open_session()
    bars = {name: OpeningBar(10., 11., 9., 2e6, daily_volume=50000,
                             suspended=sale_halted and name == OLD) for name in (OLD, BUY)}
    prints = {BUY: (1, 2400, 10.), OLD: (0, 0, 0.) if sale_halted else (1, 2400, 10.)}
    fills = fill_auction(account, sent, bars, Scenario(slippage_bps=7., capacity_fraction=.02),
                         prints, participation=.08)
    equity = sum(account.price[o] * account.quantity(o) for o in (OLD, BUY))
    return dict(requests=requests, sent=sent, used=used, planned=planned,
                fills={x['side']: x['filled_quantity'] for x in fills},
                after=equity / account.nav()['NAV'], cash=account.cash)


if __name__ == '__main__':
    for halt in (False, True):
        trace = demo(sale_halted=halt)
        print('sale halted', halt, 'fills', trace['fills'],
              'planned', format(trace['planned'], '.2%'), 'after', format(trace['after'], '.2%'))
