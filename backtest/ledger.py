"""原版 portable12.py 的账本核对摘录。仅处理外部给定的历史记录。

用法、原样保留的函数及改动见同目录 README。启用 -O 将跳过断言，因此禁止。
"""
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_UP
from math import isclose, sqrt
from statistics import mean, stdev

if not __debug__:
    raise RuntimeError('Run without -O to keep the checks enabled')


def grouped(records, key):
    """原 grouped 改为接受内存中的行，日期来自各表自身的键。"""
    d = defaultdict(list)
    for r in records:
        d[r[key]].append(r)
    return d


# 以下四个函数原样摘自 portable12.py，保留原有边界行为。
def cents(v):
    return int((Decimal(str(v))*100).to_integral_value(rounding=ROUND_HALF_UP))


def number(s):
    return int(Decimal(s))


def stat(nav):
    rates=[b/a-1 for a,b in zip(nav,nav[1:])]
    high=nav[0]
    dd=0.
    for balance in nav:
        high=max(high,balance)
        dd=max(dd,1.-balance/high)
    return {'净收益%':100*(nav[-1]/nav[0]-1),
            '年化净收益%':100*((nav[-1]/nav[0])**(252/len(rates))-1),
            '最大回撤%':100*dd,'年化波动率%':stdev(rates)*sqrt(252)*100,
            '夏普':mean(rates)*sqrt(252)/stdev(rates)}


def same(a,b,note):
    assert isclose(float(a),float(b),rel_tol=1.e-10,abs_tol=1.e-7),(a,b,note)


def ledgers(*, orders, positions, events, plan, marks, tab, initial_cash, fee, part):
    """改编自 portable12.ledgers。金额按元输入，fee 接受分、方向和执行日并返回分。

    移除固定回测区间、配置分支和私有策略上限。part 是整数百分比。
    """
    orders=grouped(orders,'execution_date')
    positions=grouped(positions,'date')
    events=grouped(events,'date')
    plan=grouped(plan,'execution')
    cash=cents(initial_cash)
    assert cents(marks[0]['cash'])==cents(marks[0]['NAV'])==cash
    qty=Counter()
    claims={}
    order_count=0
    filled=0
    previous=marks[0]
    expected=set()
    for row,current in zip(marks[1:],tab,strict=True):
        day=row['date']
        assert day==current['日期'] and day in plan and len(plan[day])==1
        a=plan[day][0]
        assert a['date']==previous['date']<day
        same(a['actual'],previous['equity_risk_exposure'],day)
        # 保留换手和现金通用约束，省去专属策略阈值检查。
        assert float(a['gross'])<=float(a['pace'])+1.e-9
        assert float(a['buy'])<=max(0.,float(a['signal_cash']))+.005
        seen=set()
        fee_sum=0
        posted={}
        assert number(a['orders'])==len(orders[day])
        for o in orders[day]:
            s=o['security']
            assert o['signal_date']==previous['date'] and s not in seen and o['order_id'] not in expected
            seen.add(s)
            expected.add(o['order_id'])
            order_count+=1
            q=number(o['filled_quantity'])
            assert number(o['quantity'])>=number(o['sent_quantity'])>=q>=0
            if not q:
                continue
            # 以 engine12.audit 的整数百分比写法代替 portable12 中的固定比例。
            assert number(o['window_status'])==1 and q<=number(o['window_quantity'])*part//100
            notional=cents(o['notional'])
            assert cents(Decimal(o['fill_price'])*q)==notional
            cost=fee(notional,o['side'],day)
            assert cost==cents(o['cash_fee'])
            fee_sum+=cost
            signed=q if o['side']=='buy' else -q
            delta=(-notional if signed>0 else notional)-cost
            posted[o['order_id']]=(s,signed,delta)
            filled+=1
        assert fee_sum==cents(row['transaction_fees'])
        for e in events[day]:
            s=e['security']
            kind=e['kind']
            amount=cents(e['cash_change'])
            if kind in ('buy','sell'):
                symbol,add,change=posted.pop(e['order_id'])
                assert s==symbol and amount==change and number(e['quantity'])==abs(add)
                qty[s]+=add
            elif kind=='share_distribution':
                qty[s]+=number(e['quantity_added'])
            elif kind=='recognize_dividend_receivable':
                assert e['claim_id'] not in claims
                claims[e['claim_id']]=cents(e['gross_receivable'])
            elif kind=='pay_dividend':
                assert claims.pop(e['claim_id'])==amount
            else:
                assert kind in ('record_dividend_entitlement','record_share_entitlement') and not amount
            cash+=amount
        assert not posted and cash==cents(row['cash']) and cash>=0
        outstanding=sum(claims.values())
        assert outstanding==cents(row['dividend_receivable'])
        h=positions[day]
        assert all(v>=0 for v in qty.values())
        assert {s:n for s,n in qty.items() if n}=={z['security']:number(z['quantity']) for z in h}
        assert len(h)==number(row['holdings'])
        value=sum(Decimal(z['price'])*number(z['quantity']) for z in h)
        assert cents(value)==cents(row['market_value'])
        total=cash+cents(value)+outstanding
        assert total==cents(row['NAV'])
        same(total/cents(initial_cash),current['收盘净值'],day)
        same(cents(value)/total,row['equity_risk_exposure'],day)
        previous=row
    assert len(expected)==sum(map(len,orders.values()))
    return order_count, filled, len(marks)
